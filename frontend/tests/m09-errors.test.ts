import {test} from 'node:test';
import assert from 'node:assert/strict';
import {setLocale,messageText} from '../src/i18n/index.ts';
import {responseError} from '../src/modules/module-localization.ts';
import {vocoderDownloadErrorMessage} from '../src/modules/spectrogram-to-audio/error-messages.ts';

test('native download codes survive the structured boundary and change language without retrying',async()=>{
 const error=responseError('m11_component_disk_full');
 const display=vocoderDownloadErrorMessage(error);
 await setLocale('zh-CN');assert.match(messageText(display),/磁盘空间不足/);
 await setLocale('en');assert.match(messageText(display),/insufficient free space/);
 await setLocale('ja');assert.match(messageText(display),/空き容量が不足/);
 await setLocale('zh-CN');
 assert.match(messageText(vocoderDownloadErrorMessage(responseError('m09_download_tls'))),/安全证书/);
 assert.match(messageText(vocoderDownloadErrorMessage(new Error('private filesystem diagnostic'))),/声码器下载或校验未完成/);
});
