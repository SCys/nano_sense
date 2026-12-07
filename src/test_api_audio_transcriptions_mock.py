import unittest
from unittest.mock import MagicMock, patch
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api_audio_transcriptions import router as audio_router


class TestAPIAudioTranscriptionsMock(unittest.TestCase):
    """使用模拟测试音频转录API（覆盖主备模型路由与降级逻辑）"""

    @classmethod
    def setUpClass(cls):
        app = FastAPI()
        app.include_router(audio_router, prefix="/v1/audio")
        cls.client = TestClient(app)

    @patch("api_audio_transcriptions.load_audio")
    @patch("api_audio_transcriptions.use_asr_recognizer")
    def test_transcription_json_format_with_sensevoice_tags(self, mock_use_asr, mock_load):
        """测试主模型 SenseVoice 转录及富文本标签过滤"""
        mock_rec = MagicMock()
        mock_rec.generate.return_value = [
            {"text": "<|zh|><|NEUTRAL|><|Speech|><|withitn|>这是测试文本。"}
        ]
        mock_use_asr.return_value.__enter__.return_value = mock_rec
        mock_load.return_value = np.zeros(16000, dtype=np.float32)

        response = self.client.post(
            "/v1/audio/transcriptions",
            files={"file": ("test.ogg", b"fake audio", "audio/ogg")},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("text", data)
        # 标签被干净滤除
        self.assertEqual(data["text"], "这是测试文本。")

    @patch("api_audio_transcriptions.load_audio")
    @patch("api_audio_transcriptions.use_asr_recognizer")
    def test_transcription_text_format(self, mock_use_asr, mock_load):
        mock_rec = MagicMock()
        mock_rec.generate.return_value = [{"text": "<|en|><|NEUTRAL|><|Speech|><|withitn|>Hello world."}]
        mock_use_asr.return_value.__enter__.return_value = mock_rec
        mock_load.return_value = np.zeros(16000, dtype=np.float32)

        response = self.client.post(
            "/v1/audio/transcriptions?response_format=text",
            files={"file": ("test.ogg", b"fake audio", "audio/ogg")},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.text, "Hello world.")

    @patch("api_audio_transcriptions.load_audio")
    @patch("api_audio_transcriptions.use_asr_recognizer")
    def test_transcription_verbose_json_with_meta(self, mock_use_asr, mock_load):
        """测试 verbose_json 响应下输出 SenseVoice 情绪与语言元数据"""
        mock_rec = MagicMock()
        mock_rec.generate.return_value = [
            {"text": "<|zh|><|HAPPY|><|Speech|><|withitn|>分段文本"}
        ]
        mock_use_asr.return_value.__enter__.return_value = mock_rec
        mock_load.return_value = np.zeros(16000, dtype=np.float32)

        response = self.client.post(
            "/v1/audio/transcriptions?response_format=verbose_json",
            files={"file": ("test.ogg", b"fake audio", "audio/ogg")},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("segments", data)
        self.assertEqual(len(data["segments"]), 1)
        self.assertEqual(data["segments"][0]["text"], "分段文本")
        self.assertEqual(data["model"], "SenseVoice-Small")
        self.assertIn("meta", data)
        self.assertEqual(data["meta"]["language"], "zh")
        self.assertEqual(data["meta"]["emotion"], "HAPPY")

    @patch("api_audio_transcriptions.load_audio")
    @patch("api_audio_transcriptions.use_fallback_asr_recognizer")
    @patch("api_audio_transcriptions.use_asr_recognizer")
    def test_routing_to_fallback_on_hotwords(self, mock_use_primary, mock_use_fallback, mock_load):
        """测试携带 hotwords 时优先路由至具备热词偏置能力的 SeACo-Paraformer"""
        mock_rec = MagicMock()
        mock_rec.generate.return_value = [{"text": "包含专有热词的文本"}]
        mock_use_fallback.return_value.__enter__.return_value = mock_rec
        mock_load.return_value = np.zeros(16000, dtype=np.float32)

        response = self.client.post(
            "/v1/audio/transcriptions?hotwords=阿里巴巴%20达摩院&response_format=verbose_json",
            files={"file": ("test.ogg", b"fake audio", "audio/ogg")},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["text"], "包含专有热词的文本")
        self.assertEqual(data["model"], "SeACo-Paraformer")
        # 主模型未被调用
        mock_use_primary.assert_not_called()
        # 备用模型被调用
        mock_use_fallback.assert_called_once()

    @patch("api_audio_transcriptions.load_audio")
    @patch("api_audio_transcriptions.use_fallback_asr_recognizer")
    @patch("api_audio_transcriptions.use_asr_recognizer")
    def test_auto_fallback_on_primary_error(self, mock_use_primary, mock_use_fallback, mock_load):
        """测试主模型抛错时自动降级至备用模型转录"""
        mock_use_primary.side_effect = RuntimeError("Primary CUDA error")

        mock_fallback_rec = MagicMock()
        mock_fallback_rec.generate.return_value = [{"text": "降级模型成功转录"}]
        mock_use_fallback.return_value.__enter__.return_value = mock_fallback_rec
        mock_load.return_value = np.zeros(16000, dtype=np.float32)

        response = self.client.post(
            "/v1/audio/transcriptions?response_format=verbose_json",
            files={"file": ("test.ogg", b"fake audio", "audio/ogg")},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["text"], "降级模型成功转录")
        self.assertIn("Fallback", data["model"])

    @patch("api_audio_transcriptions.load_audio")
    @patch("api_audio_transcriptions.use_fallback_asr_recognizer")
    @patch("api_audio_transcriptions.use_asr_recognizer")
    def test_transcription_both_fail_500(self, mock_use_primary, mock_use_fallback, mock_load):
        """测试主备模型均失败时返回 500 异常"""
        mock_use_primary.side_effect = RuntimeError("Primary failure")
        mock_use_fallback.side_effect = RuntimeError("Fallback failure")
        mock_load.return_value = np.zeros(16000, dtype=np.float32)

        response = self.client.post(
            "/v1/audio/transcriptions",
            files={"file": ("test.ogg", b"fake audio", "audio/ogg")},
        )
        self.assertEqual(response.status_code, 500)
        data = response.json()
        self.assertIn("detail", data)
        self.assertEqual(data["detail"]["error"], "transcription_failed")

    @patch("api_audio_transcriptions.load_audio")
    @patch("api_audio_transcriptions.use_fallback_asr_recognizer")
    @patch("api_audio_transcriptions.use_asr_recognizer")
    def test_multipart_form_params_routing_and_options(self, mock_use_primary, mock_use_fallback, mock_load):
        """测试 OpenAI 标准 multipart/form-data 传参（model/hotwords/response_format）生效"""
        mock_rec = MagicMock()
        mock_rec.generate.return_value = [{"text": "表单参数热词测试"}]
        mock_use_fallback.return_value.__enter__.return_value = mock_rec
        mock_load.return_value = np.zeros(16000, dtype=np.float32)

        response = self.client.post(
            "/v1/audio/transcriptions",
            files={"file": ("test.ogg", b"fake audio", "audio/ogg")},
            data={
                "model": "paraformer",
                "hotwords": "通义千问",
                "response_format": "verbose_json",
            },
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["text"], "表单参数热词测试")
        self.assertEqual(data["model"], "SeACo-Paraformer")
        mock_use_primary.assert_not_called()
        mock_use_fallback.assert_called_once()
        _, gen_kwargs = mock_rec.generate.call_args
        self.assertEqual(gen_kwargs.get("hotword"), "通义千问")

    @patch("api_audio_transcriptions.load_audio")
    @patch("api_audio_transcriptions.use_asr_recognizer")
    def test_funasr_sensevoice_tags_and_multisegment_meta(self, mock_use_asr, mock_load):
        """测试 FunASR 实际标签（SURPRISED/DISGUSTED/FEARFUL/Breath）及多段 VAD 结果解析"""
        mock_rec = MagicMock()
        mock_rec.generate.return_value = [
            {"text": "<|en|><|NEUTRAL|><|Speech|><|withitn|>Hello world."},
            {"text": "<|en|><|SURPRISED|><|Breath|><|withitn|>Amazing!"},
        ]
        mock_use_asr.return_value.__enter__.return_value = mock_rec
        mock_load.return_value = np.zeros(16000, dtype=np.float32)

        response = self.client.post(
            "/v1/audio/transcriptions?response_format=verbose_json",
            files={"file": ("test.ogg", b"fake audio", "audio/ogg")},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["text"], "Hello world. Amazing!")
        self.assertEqual(data["meta"]["language"], "en")
        self.assertEqual(data["meta"]["emotion"], "SURPRISED")
        self.assertEqual(data["meta"]["audio_event"], "Breath")

    @patch("api_audio_transcriptions.use_fallback_asr_recognizer")
    @patch("api_audio_transcriptions.use_asr_recognizer")
    def test_empty_audio_file_returns_400_without_loading_models(self, mock_use_primary, mock_use_fallback):
        """测试空音频文件直接返回 400 且不触发任何模型加载"""
        response = self.client.post(
            "/v1/audio/transcriptions",
            files={"file": ("empty.wav", b"", "audio/wav")},
        )
        self.assertEqual(response.status_code, 400)
        mock_use_primary.assert_not_called()
        mock_use_fallback.assert_not_called()

    @patch("api_audio_transcriptions.load_audio")
    @patch("api_audio_transcriptions.use_fallback_asr_recognizer")
    @patch("api_audio_transcriptions.use_asr_recognizer")
    def test_corrupt_audio_returns_400_without_loading_models(self, mock_use_primary, mock_use_fallback, mock_load):
        """测试损坏音频前置解码失败直接返回 400，不触发主备模型加载"""
        mock_load.side_effect = RuntimeError("decode error")
        response = self.client.post(
            "/v1/audio/transcriptions",
            files={"file": ("corrupt.wav", b"not valid audio", "audio/wav")},
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"]["error"], "invalid_audio")
        mock_use_primary.assert_not_called()
        mock_use_fallback.assert_not_called()

    @patch("api_audio_transcriptions.load_audio")
    @patch("api_audio_transcriptions.use_asr_recognizer")
    def test_response_format_case_normalization_and_sdk_granularities(self, mock_use_asr, mock_load):
        """测试 response_format 大小写/空格规范化及 OpenAI SDK 的 timestamp_granularities[] 字段"""
        mock_rec = MagicMock()
        mock_rec.generate.return_value = [{"text": "<|zh|><|NEUTRAL|><|Speech|><|withitn|>规范化测试"}]
        mock_use_asr.return_value.__enter__.return_value = mock_rec
        mock_load.return_value = np.zeros(16000, dtype=np.float32)

        resp_text = self.client.post(
            "/v1/audio/transcriptions",
            files={"file": ("test.ogg", b"fake audio", "audio/ogg")},
            data={"response_format": " TEXT "},
        )
        self.assertEqual(resp_text.status_code, 200)
        self.assertEqual(resp_text.text, "规范化测试")

        resp_seg = self.client.post(
            "/v1/audio/transcriptions",
            files={"file": ("test.ogg", b"fake audio", "audio/ogg")},
            data={"timestamp_granularities[]": "segment"},
        )
        self.assertEqual(resp_seg.status_code, 200)
        self.assertIn("segments", resp_seg.json())

    @patch("api_audio_transcriptions.is_primary_asr_sensevoice", return_value=False)
    @patch("api_audio_transcriptions.load_audio")
    @patch("api_audio_transcriptions.use_asr_recognizer")
    def test_non_sensevoice_primary_model_config(self, mock_use_asr, mock_load, _mock_is_sv):
        """测试配置非 SenseVoice 主模型时不传递 use_itn/language 且模型名动态适配"""
        mock_rec = MagicMock()
        mock_rec.generate.return_value = [{"text": "通用主模型输出"}]
        mock_use_asr.return_value.__enter__.return_value = mock_rec
        mock_load.return_value = np.zeros(16000, dtype=np.float32)

        response = self.client.post(
            "/v1/audio/transcriptions?response_format=verbose_json",
            files={"file": ("test.ogg", b"fake audio", "audio/ogg")},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["text"], "通用主模型输出")
        self.assertEqual(data["model"], "FunASR-Primary")
        self.assertNotIn("meta", data)
        _, gen_kwargs = mock_rec.generate.call_args
        self.assertNotIn("use_itn", gen_kwargs)
        self.assertNotIn("language", gen_kwargs)


if __name__ == "__main__":
    unittest.main()
