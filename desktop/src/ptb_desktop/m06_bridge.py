"""M06 local file handles and the existing durable host. No scientific work."""
from .native_i18n import native_error
from .file_provider import FileAccessError
from .media_formats import is_media_file
from .task_bridge import PROJECT


class M06Bridge:
    def __init__(self,bridge):self.bridge=bridge

    def invoke(self,body):
        if body['op']=='m06_parameters':
            raw=body['text'].encode('utf8')
            if not 0<len(raw)<=2_000_000:raise native_error(FileAccessError('完整参数超过 2 MB'),'errors.m06.parameterSize')
            return self.bridge.service.import_input(raw,'m06-parameters.csv','table')
        if body['op']=='m06_source':
            raw,sha=self.bridge.provider.read(body['id']);entry=self.bridge.provider.entries[body['id']]
            if len(raw)>8_000_000 or not is_media_file(entry.name):raise FileAccessError('声学参数合成支持 8 MB 以内的音视频参考音频')
            if body.get('sha256') and body['sha256']!=sha:raise FileAccessError('源音频已变化')
            return self.bridge.service.import_input(raw,self.bridge.provider.audio_filename(body['id']),'audio')
        if body['op']=='m06_create':
            if body['body'].get('project_id')!=PROJECT:raise FileAccessError('项目不匹配')
            return self.bridge.service.request('/api/v1/jobs/m06/create','POST',body['body'])
        raise FileAccessError('声学参数合成操作不可用')
