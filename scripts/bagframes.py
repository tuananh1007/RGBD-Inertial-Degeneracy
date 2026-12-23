"""Color/depth frames of a recording at given times (s from its start)."""
import numpy as np, cv2
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore
TS = get_typestore(Stores.ROS1_NOETIC)
def decode(m):
    e = m.encoding.lower(); b = bytes(m.data)
    if e in ('16uc1', 'mono16'): return np.frombuffer(b, np.uint16).reshape(m.height, m.step // 2)[:, :m.width].astype(np.float32) * 0.001
    if e == '32fc1': return np.frombuffer(b, np.float32).reshape(m.height, m.step // 4)[:, :m.width].copy()
    a = np.frombuffer(b, np.uint8).reshape(m.height, m.step, )[:, :m.width * (1 if e == 'mono8' else 3)]
    if e == 'mono8': return np.repeat(a[:, :, None], 3, 2)
    a = a.reshape(m.height, m.width, 3)
    return a[:, :, ::-1].copy() if e == 'bgr8' else a.copy()
def conns(r, kind): return [c for c in r.connections if c.topic.endswith({'color': 'color/image_raw', 'depth': 'depth/image_rect_raw'}[kind])]
def at(path, times, half=0.12):
    """[(t, color, depth)] nearest to each time; stamps are the headers'."""
    out = []
    with Reader(path) as r:
        for t in times:
            got = {}
            for k in ('color', 'depth'):
                best = None
                for c, ts, raw in r.messages(connections=conns(r, k), start=r.start_time + int((t - half) * 1e9) if t > half else None, stop=r.start_time + int((t + half) * 1e9)):
                    d = abs((ts - r.start_time) / 1e9 - t)
                    if best is None or d < best[0]: best = (d, c, raw)
                if best is not None:
                    m = TS.deserialize_ros1(best[2], best[1].msgtype); got[k] = (m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, decode(m))
            if len(got) == 2: out.append((got['color'][0], got['color'][1], got['depth'][1]))
            else: print('missing', path, t, list(got))
    return out

def at_depth_time(path, t, half=0.12, max_delta_ms=50):
    """Keep the depth panel at the requested bag time and match RGB by sensor header time.

    Return the two original ROS messages so that callers can check the time offset
    before decoding. The existing at() interface remains unchanged for other figures.
    """
    def header_ns(m):
        return m.header.stamp.sec * 10**9 + m.header.stamp.nanosec

    with Reader(path) as bag:
        start = bag.start_time + int((t - half) * 1e9) if t > half else None
        stop = bag.start_time + int((t + half) * 1e9)
        depth_raw = min(bag.messages(connections=conns(bag, 'depth'), start=start, stop=stop),
                        key=lambda r: abs((r[1] - bag.start_time) / 1e9 - t), default=None)
        if depth_raw is None:
            raise ValueError(f'No depth frame for {path} at {t} s')
        conn, _, raw = depth_raw
        depth = TS.deserialize_ros1(raw, conn.msgtype)
        color = None
        best = float('inf')
        for conn, _, raw in bag.messages(connections=conns(bag, 'color'), start=start, stop=stop):
            candidate = TS.deserialize_ros1(raw, conn.msgtype)
            delta = abs(header_ns(candidate) - header_ns(depth))
            if delta < best:
                best, color = delta, candidate
        if color is None or best >= max_delta_ms * 1e6:
            raise ValueError(f'No synchronized color frame for {path} at {t} s')
        return color, depth
