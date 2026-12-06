"""Qt-facing M16 capability, separate from server jobs and existing databases."""
from .recording.service import RecordingService
from .native_i18n import native_text


class M16Bridge:
    def __init__(self,parent=None,data_root=None):
        self.parent=parent;self.service=RecordingService();self.last_error=''

    @property
    def recording(self):return self.service.recording

    @property
    def capturing(self):return bool(self.service.capture)

    def choose(self,purpose):
        from PyQt6.QtWidgets import QFileDialog
        if purpose == 'wave':
            selected, _ = QFileDialog.getSaveFileName(self.parent, native_text(self.parent, 'recording.saveFreeWave'),
                                                      'recording.wav', 'WAV (*.wav)')
            return self.service.grant(selected, purpose) if selected else None
        if purpose not in ('new','open','export'):raise ValueError('不支持的目录选择用途')
        title=native_text(self.parent,{'new':'recording.newFolder','open':'recording.openFolder','export':'recording.exportFolder'}[purpose])
        selected=QFileDialog.getExistingDirectory(self.parent,title,'')
        return self.service.grant(selected,purpose) if selected else None

    def dispatch(self,body):
        if not isinstance(body,dict):raise ValueError('录音请求格式无效')
        try:return self.service.dispatch(body)
        except Exception as exc:self.last_error=str(exc);raise

    def close(self):return self.service.close()
