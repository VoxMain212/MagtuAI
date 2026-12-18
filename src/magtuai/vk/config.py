"""Settings supplied by the application or the local environment."""

from dataclasses import dataclass, field
import os
import re


@dataclass(frozen=True)
class VkConfig:
    group_id: int
    token: str = field(repr=False)
    api_version: str = "5.199"  # contracts/manifest.v1.json

    def __post_init__(self) -> None:
        if type(self.group_id) is not int or self.group_id <= 0:
            raise ValueError("VK_GROUP_ID должен быть положительным ID сообщества.")
        if not isinstance(self.token, str) or not self.token or any(c.isspace() for c in self.token):
            raise ValueError("Укажите ключ сообщества в VK_GROUP_TOKEN.")
        if not isinstance(self.api_version, str) or not re.fullmatch(r"[0-9]+\.[0-9]+", self.api_version):
            raise ValueError("Некорректная версия VK_API_VERSION.")

    @classmethod
    def from_env(cls) -> "VkConfig":
        try:
            group = int(os.environ.get("VK_GROUP_ID", ""))
        except ValueError:
            raise ValueError("Укажите числовой VK_GROUP_ID.") from None
        return cls(group, os.environ.get("VK_GROUP_TOKEN", "").strip(),
                   os.environ.get("VK_API_VERSION", "5.199"))
