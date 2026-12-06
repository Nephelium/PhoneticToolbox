"""Writable user state, separate from bundled read-only resources."""
import json
import os
from pathlib import Path
import threading
from phonetic_core.vocal_tract.trajectory import validate_frames, validate_pitch_curve, validate_pressure_curve
from phonetic_core.vocal_tract.perturbation import validate_perturbation
from phonetic_core.vocal_tract.suprasegmentals import validate_features
from phonetic_core.vocal_tract.sequence_controls import validate_global_controls
from phonetic_core.vocal_tract.preset_library import LibraryProfile, validate_presets, favorites, initial_library

DEFAULT_FAVORITES=['a','i','u','e','o','E','y','2','l','n','t']


def profile_directory():
    return Path(os.environ.get('LOCALAPPDATA', Path.home()/'.local/share'))/'PhoneticToolbox/vocal_tract'


def _read_json_object(path, max_bytes, size_error, format_error):
    if path.stat().st_size > max_bytes:
        raise ValueError(size_error)
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(format_error) from exc
    if not isinstance(data, dict):
        raise ValueError(format_error)
    return data


class ProfileStore(LibraryProfile):
    def __init__(self, directory, *, legacy_directory=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.legacy=Path(legacy_directory) if legacy_directory else None
        self.root_directory=self.directory;self.legacy_root=self.legacy

    def set_speaker(self,speaker):
        if speaker not in ('JD2','JD2-2D','W02','W02-2D'):raise ValueError('无效的声道模型')
        target=self.root_directory if speaker=='JD2' else self.root_directory/'speakers'/speaker
        target.mkdir(parents=True,exist_ok=True)
        self.directory=target
        self.legacy=self.legacy_root if speaker=='JD2' else None

    def load_frames(self, engine):
        return self.load_sequence(engine)['frames']

    def load_sequence(self, engine):
        with self.lock:
            path = self.directory/'keyframes.json'
            if not path.exists() and self.legacy:
                path = self.legacy/'keyframes.json'
            if not path.exists():
                return {'frames': [], 'pitch_curve': []}
            # Report malformed state; never silently replace a user's saved poses.
            saved = _read_json_object(path, 8_000_000, '姿势文件超过读取容量', '姿势文件已损坏，原数据已保留')
            if 'frames' not in saved:
                raise ValueError('姿势文件已损坏，原数据已保留')
            result = {
                'frames': validate_frames(engine, saved['frames'], for_storage=True),
                'pitch_curve': validate_pitch_curve(saved.get('pitch_curve', [])),
            }
            pressure = validate_pressure_curve(saved.get('pressure_curve', []))
            if pressure:
                result['pressure_curve'] = pressure
            perturbation = validate_perturbation(saved.get('perturbation'))
            if perturbation is not None:
                result['perturbation'] = perturbation
            controls = validate_global_controls(engine, saved.get('global_controls'))
            if controls:
                result['global_controls'] = controls
            features = validate_features(engine, saved.get('features'))
            if features:
                result['features'] = features
            return result

    def save_frames(self, frames, pitch_curve=None, pressure_curve=None, perturbation=None, global_controls=None,features=None):
        with self.lock:
            target = self.directory/'keyframes.json'
            temporary = target.with_suffix(f'.{os.getpid()}.tmp')
            pressure=validate_pressure_curve(pressure_curve or [])
            perturbation=validate_perturbation(perturbation)
            temporary.write_text(json.dumps({'version':3,'frames':frames,'pitch_curve':validate_pitch_curve(pitch_curve or []),**({'pressure_curve':pressure} if pressure else {}),**({'perturbation':perturbation} if perturbation is not None else {}),**({'global_controls':global_controls} if global_controls else {}),**({'features':features} if features else {})},ensure_ascii=False,allow_nan=False),encoding='utf-8')
            temporary.replace(target)

    def validate_presets(self,engine,presets):return validate_presets(engine,presets)

    @staticmethod
    def _legacy_male_banks(engine, library):
        sets = library['sets']
        if library.get('factory_seeded') or len(sets) >= 100 or any(s.get('id') == 'jlw-pinyin-refit' or s.get('name') == '普通话拼音' for s in sets):
            return library
        path = engine.resource_dir / 'mandarin-pinyin.json'
        if path.is_file():
            try:
                bank = json.loads(path.read_bytes())
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError('默认构型库文件已损坏') from exc
            if not isinstance(bank, dict) or not isinstance(bank.get('id'), str) or not isinstance(bank.get('name'), str):
                raise ValueError('默认构型库文件已损坏')
            if len(json.dumps(library, ensure_ascii=False).encode()) + path.stat().st_size + 8192 < 8_000_000:
                sets.append(bank)
        return library

    def male_source_sets(self, engine, speaker, operation):
        directory = self.root_directory if speaker == 'JD2' else self.root_directory / 'speakers' / speaker
        if directory.is_dir():
            source = ProfileStore(directory, legacy_directory=self.legacy_root if speaker == 'JD2' else None)
            library = source._read_library()
            if library is None:
                presets = source._legacy_preset_rows()
                if any(not isinstance(p, dict) or not isinstance(p.get('id'), str) for p in presets):
                    raise ValueError('构形库文件已损坏，原数据已保留')
                available = set(engine.presets) | {k.replace('@w02:', '@jd2:', 1) for k in engine.starter_poses} | {p['id'] for p in presets}
                library = initial_library(presets, [k for k in source._legacy_favorites() if k in available])
        else:
            library = initial_library([], DEFAULT_FAVORITES)
        sets = library.get('sets') if isinstance(library, dict) else None
        if not isinstance(sets, list) or any(not isinstance(item, dict) or not isinstance(item.get('id'), str) or not isinstance(item.get('name'), str) for item in sets):
            raise ValueError('构型套装记录无效，原数据已保留')
        if library.get('factory_seeded'):
            return [{**s, 'factory_seeded': True} for s in sets]
        return self._legacy_male_banks(engine, library)['sets']

    def _read_library(self):
        with self.lock:
            path = self.directory / 'preset-libraries.json'
            if not path.exists():
                return None
            return _read_json_object(path, 8_000_000, '构型套装超过读取容量', '构型套装记录无效，原数据已保留')

    def _write_library(self,value):
        with self.lock:
            path=self.directory/'preset-libraries.json';temp=path.with_suffix(f'.{os.getpid()}.tmp')
            temp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False),encoding='utf-8')
            temp.replace(path)

    def _legacy_presets(self,engine):
        return self.validate_presets(engine,self._legacy_preset_rows())

    def _legacy_preset_rows(self):
        with self.lock:
            path = self.directory / 'presets.json'
            if not path.exists() and self.legacy:
                path = self.legacy / 'presets.json'
            if not path.exists():
                return []
            saved = _read_json_object(path, 8_000_000, '构形库超过读取容量', '构形库文件已损坏，原数据已保留')
            if saved.get('version') not in (1, 2):
                raise ValueError('构形库版本不匹配')
            presets = saved.get('presets')
            if not isinstance(presets, list):
                raise ValueError('构形库文件已损坏，原数据已保留')
            return presets

    def _legacy_favorites(self):
        with self.lock:
            path = self.directory / 'favorites.json'
            if not path.exists() and self.legacy:
                path = self.legacy / 'favorites.json'
            if not path.exists():
                return list(DEFAULT_FAVORITES)
            saved = _read_json_object(path, 100_000, '常用构形设置过大', '常用构形设置已损坏，原数据已保留')
            if saved.get('version') != 1:
                raise ValueError('常用构形设置版本不匹配')
            return self.validate_favorites(saved.get('ids'))

    validate_favorites=staticmethod(favorites)
