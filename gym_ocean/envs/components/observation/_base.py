"""
传感器配置基类。

所有传感器 Config（FLSConfig / DVLConfig / AcousticBeaconConfig）共享的
from_dict + 预设注册机制。子类只需声明 _PRESETS 字典即可支持 preset 分派。
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, ClassVar, Dict, Optional


@dataclass
class BaseSensorConfig:
    """
    传感器配置基类。

    子类约定：
    1. 声明 `_PRESETS: ClassVar[Dict[str, str]]`，key 为 preset 名，value 为类方法名。
       例如 `_PRESETS = {'no_noise': 'no_noise', 'navigation': 'navigation'}`
    2. 对应的类方法（如 `cls.no_noise()`）返回预设实例。
    3. 调用 `from_dict({'preset': 'no_noise', ...})` 时会自动分派到类方法，
       然后用剩余 key 覆盖对应字段。
    """

    _PRESETS: ClassVar[Dict[str, str]] = {}

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> 'BaseSensorConfig':
        """从字典构建配置，支持 preset 快捷预设 + 字段覆盖。"""
        if not data:
            return cls()

        data = dict(data)
        preset = data.pop('preset', None)

        cfg: BaseSensorConfig
        if preset and preset in cls._PRESETS:
            factory = getattr(cls, cls._PRESETS[preset])
            cfg = factory()
        else:
            cfg = cls()

        valid = {f.name for f in fields(cls)}
        for k, v in data.items():
            if k in valid:
                setattr(cfg, k, v)

        return cfg
