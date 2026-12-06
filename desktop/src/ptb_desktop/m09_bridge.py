"""Native picker grants; Python paths never come from task JSON or HTTP."""
import json
from pathlib import Path
from uuid import uuid4
from .file_provider import checked_path,FileAccessError
from .native_i18n import native_error

RECONSTRUCTION_ERRORS={
    'invalid_spectrogram_audio':('invalidAudio','音频需为 30 秒内、8000–96000 Hz 的单声道或双声道文件。'),
    'invalid_spectrogram_image':('invalidImage','图片格式无效，请使用 PNG、JPEG 或 BMP 图片。'),
    'invalid_image_corners':('invalidCorners','四点须按左上、右上、右下、左下围成有效区域。'),
    'spectrogram_budget':('inputBudget','输入或笔迹超过预算，请缩小图片、缩短音频或减少笔迹。'),
    'preview_busy':('previewBusy','另一个预览正在处理，请稍后重试。'),
    'preview_timeout':('previewTimeout','频谱预览超时，请缩小输入后重试。'),
    'preview_resource_failed':('previewFailed','频谱预览或参数预测服务暂不可用，请稍后重试。'),
    'preview_platform_unverified':('previewFailed','频谱预览或参数预测服务暂不可用，请稍后重试。'),
    'input_unavailable':('inputUnavailable','源文件已失效，请重新选择。'),
    'm09_parameter_download_failed':('parameterDownloadFailed','参数预测模型下载或校验失败，请检查网络后重试。'),
    'm09_parameter_model_invalid':('parameterModelInvalid','内置参数预测模型读取失败，请检查应用安装完整性。'),
    'm09_prediction_out_of_range':('predictionOutOfRange','预测结果超出支持范围，请检查图片标定或手动填写窗长和 dB。'),
    'task_service_unavailable':('serviceUnavailable','本机重建任务服务暂不可用，请稍后重试。'),
    'job_limit_reached':('jobLimitReached','当前重建任务数量已达上限，请等待现有任务完成后重试。'),
    'analysis_resource_limit':('resourceLimit','图片或计算超过资源限制，请缩小图片或减少迭代次数后重试。'),
    'execution_failed':('executionFailed','频谱处理未能完成，请检查图片格式和运行环境后重试。'),
}


def reconstruction_http_error(exc):
    try:
        payload=json.load(exc)
        code=payload.get('detail') if isinstance(payload,dict) else None
    except (ValueError,OSError,AttributeError):
        code=None
    key,message=RECONSTRUCTION_ERRORS.get(code if isinstance(code,str) else '',('invalidInput','频谱参数或输入无效，请检查范围后重试。'))
    return native_error(FileAccessError(message),'errors.reconstruction.'+key)

MESSAGES={
    'm09_python_invalid':'请选择已有环境中的 python.exe。',
    'm09_gpu_unavailable':'这个环境无法使用 CUDA，请核对 GPU 版 PyTorch 和显卡驱动。',
    'm09_python_dependencies':'这个环境缺少推理依赖，需要 torch、numpy、scipy、librosa、matplotlib 和 huggingface-hub。',
    'm09_python_changed':'Python 环境已改变，请重新选择并检查兼容性。',
    'm09_vocoder_failed':'模型试运行失败，请检查共享环境兼容性或选择其他环境。',
    'm09_python_check_failed':'Python 环境检查未完成，请确认选择了可运行的 Python 环境。',
}

MESSAGE_KEYS={'m09_python_invalid': 'errors.m09.pythonInvalid', 'm09_gpu_unavailable': 'errors.m09.gpuUnavailable', 'm09_python_dependencies': 'errors.m09.pythonDependencies', 'm09_python_changed': 'errors.m09.pythonChanged', 'm09_vocoder_failed': 'errors.m09.vocoderTrialFailed', 'm09_python_check_failed': 'errors.m09.pythonCheckIncomplete'}


class M09Bridge:
    def __init__(self):self.grants={}

    def grant(self,path):
        path=Path(path).absolute();checked_path(path)
        from ptb_worker.m09_runtime import fingerprint
        try:identity=fingerprint(path)
        except ValueError as exc:raise native_error(FileAccessError(MESSAGES.get(str(exc),MESSAGES['m09_python_invalid'])),MESSAGE_KEYS.get(str(exc),MESSAGE_KEYS['m09_python_invalid'])) from None
        key=uuid4().hex;self.grants={key:identity}
        return dict(id=key,name=path.parent.name+' / '+path.name)

    def check(self,grant):
        from ptb_worker.m09_runtime import check_and_register,fingerprint
        identity=self.grants.get(grant)
        if identity is None:raise FileAccessError('请先选择已有 Python 环境。')
        try:
            if fingerprint(identity['path'])!=identity:raise ValueError('m09_python_changed')
            return check_and_register(identity['path'])
        except ValueError as exc:raise native_error(FileAccessError(MESSAGES.get(str(exc),MESSAGES['m09_python_check_failed'])),MESSAGE_KEYS.get(str(exc),MESSAGE_KEYS['m09_python_check_failed'])) from None
