"""Chunked CSV import and disk-backed, lossless caches for large reviews."""
import csv
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from threading import Lock
import numpy as np
import pandas as pd

TEXT_COLUMNS = {'SessionID', 'FlowDirection', 'SwitchState', 'PressureControlMode',
                'PressureControlState', 'PressureControlLog'}
CACHE_VERSION = 1
_HEADER_CSV_LOCK = Lock()


def read_header(path):
    path = Path(path)
    metadata = {}
    with _HEADER_CSV_LOCK, path.open(encoding='utf-8-sig', newline='') as handle:
        original_limit = csv.field_size_limit()
        # Keep CSV quoting for history fields. Older Python on Windows uses
        # a signed 32-bit C long for this process-wide parser setting.
        header_limit = min(path.stat().st_size, 2**31 - 1)
        try:
            csv.field_size_limit(max(original_limit, header_limit))
            for row in csv.reader(handle):
                if row and row[0].strip() == '# Metadata' and len(row) >= 3:
                    metadata[row[1]] = ','.join(row[2:])
                elif row and not row[0].lstrip().startswith('#'):
                    return metadata, [name.strip() for name in row]
        finally:
            csv.field_size_limit(original_limit)
    raise ValueError('CSV 헤더를 찾을 수 없습니다.')


def validate_data(data, allow_frequency_gaps=False):
    if not {'Time_s', 'Frequency_Hz'} <= set(data):
        raise ValueError('Time_s, Frequency_Hz 열이 필요합니다.')
    if len(data) < 20:
        raise ValueError('표본이 20개 미만입니다.')
    t, f = data.Time_s.to_numpy(), data.Frequency_Hz.to_numpy()
    # Keep validation memory bounded as well as the parser.
    previous = -np.inf
    for left in range(0, len(t), 250000):
        x, y = t[left:left + 250000], f[left:left + 250000]
        if not np.isfinite(x).all() or (not allow_frequency_gaps and not np.isfinite(y).all()):
            raise ValueError('시간·주파수에 결측값이 있습니다.')
        if x[0] <= previous or np.any(np.diff(x) <= 0):
            raise ValueError('시간이 중복되거나 역전되었습니다. 원본 시간축을 먼저 확인하세요.')
        previous = x[-1]


def load_review_csv(path, *, use_cache=None, cache_root=None, progress=None, cancelled=None):
    """Preserve every column and float64 sample, using mmap above 32 MB.

    Text columns are dictionary encoded. No pickle is read from a cache.
    Only a fully written, validated manifest makes a cache reusable.
    """
    path = Path(path).resolve()
    metadata, columns = read_header(path)
    if not {'Time_s', 'Frequency_Hz'} <= set(columns):
        raise ValueError('Time_s, Frequency_Hz 열이 필요합니다.')
    def check():
        if cancelled and cancelled():
            from particle_detection import AnalysisCancelled
            raise AnalysisCancelled()
    stat = path.stat()
    if use_cache is None:
        use_cache = stat.st_size >= 32 * 1024 ** 2
    if not use_cache:
        check()
        data = pd.read_csv(path, comment='#', encoding='utf-8-sig', low_memory=False,float_precision='round_trip')
        data.columns = data.columns.str.strip()
        for name in data:
            if name not in TEXT_COLUMNS:
                data[name] = pd.to_numeric(data[name], errors='coerce')
        validate_data(data, allow_frequency_gaps=True)
        check()
        data.attrs['import'] = dict(cache_hit=False, cache_path=None)
        return data, metadata
    with path.open('rb') as handle:
        prefix = hashlib.sha256(handle.read(65536)).hexdigest()
    identity = dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                    prefix=prefix, version=CACHE_VERSION)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
    root = Path(cache_root) if cache_root else path.parent / '.particle_review_cache'
    root.mkdir(parents=True, exist_ok=True)
    target = root / key
    pointer = root / (key + '.json')
    try:
        candidate = root / json.loads(pointer.read_text(encoding='utf-8'))['folder']
        if candidate.resolve().parent == root.resolve():
            target = candidate
    except (OSError, ValueError, KeyError):
        pass
    def restore(folder):
        info = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        if info['identity'] != identity or info['columns'] != columns:
            raise ValueError('캐시 원본이 변경되었습니다.')
        arrays = {}
        for index, name in enumerate(columns):
            text = name in TEXT_COLUMNS
            dtype = np.int32 if text else np.float64
            source = folder / f'{index}.bin'
            if source.stat().st_size != info['rows'] * np.dtype(dtype).itemsize:
                raise ValueError('불완전한 캐시입니다.')
            values = np.memmap(source, dtype=dtype, mode='c', shape=(info['rows'],))
            arrays[name] = (pd.Categorical.from_codes(values, info['categories'][name]) if text else values)
        data = pd.DataFrame(arrays, copy=False)
        data.attrs['import'] = dict(cache_hit=True, cache_path=str(folder))
        return data
    if (target / 'manifest.json').exists():
        try:
            check()
            return restore(target), metadata
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            # Rebuild a damaged cache in a fresh directory; mapped files may be open.
            pass
    build = Path(tempfile.mkdtemp(prefix='import-', dir=root))
    handles = []
    reader = None
    try:
        handles = [(build / f'{index}.bin').open('wb') for index in range(len(columns))]
        categories = {name: [] for name in columns if name in TEXT_COLUMNS}
        category_maps = {name: {} for name in categories}
        count = 0
        # Parse once; metadata scanning ended at the header rather than traversing all rows.
        reader = pd.read_csv(path, comment='#', encoding='utf-8-sig',
                             chunksize=250000, low_memory=False,float_precision='round_trip')
        for chunk in reader:
            check()
            chunk.columns = chunk.columns.str.strip()
            for index, name in enumerate(columns):
                if name in TEXT_COLUMNS:
                    codes, unique = pd.factorize(chunk[name], sort=False)
                    mapped = []
                    for value in unique:
                        value = str(value)
                        if value not in category_maps[name]:
                            category_maps[name][value] = len(categories[name])
                            categories[name].append(value)
                        mapped.append(category_maps[name][value])
                    lookup = np.asarray(mapped + [-1], dtype=np.int32)
                    values = lookup[codes]
                else:
                    values = pd.to_numeric(chunk[name], errors='coerce').to_numpy(dtype=np.float64)
                values.tofile(handles[index])
            count += len(chunk)
            if progress:
                progress(count)
        reader.close()
        for handle in handles:
            handle.close()
        check()
        now = path.stat()
        if (now.st_size, now.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
            raise ValueError('불러오는 동안 원본 CSV가 변경되었습니다. 다시 여세요.')
        manifest = dict(identity=identity, columns=columns, rows=count, categories=categories)
        (build / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf-8')
        data = restore(build)
        validate_data(data, allow_frequency_gaps=True)
        # Do not rename an open mmap directory on Windows. The small pointer is atomic.
        # The completed directory itself is the cache; a pointer below selects it.
        pointer = root / (key + '.json')
        temp_pointer = build / 'pointer.json'
        temp_pointer.write_text(json.dumps(dict(folder=build.name)), encoding='utf-8')
        os.replace(temp_pointer, pointer)
        data.attrs['import']['cache_hit'] = False
        return data, metadata
    except BaseException:
        if reader is not None:reader.close()
        for handle in handles:
            handle.close()
        # Only remove this import's checked temporary directory, never a source path.
        if build.resolve().parent == root.resolve():
            shutil.rmtree(build, ignore_errors=True)
        raise
