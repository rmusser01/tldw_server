"""Configuration defaults shared by the Chat completion pipeline and API adapters."""

from __future__ import annotations

import os

from tldw_Server_API.app.core.Chat.completion_errors import _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS
from tldw_Server_API.app.core.config import load_comprehensive_config
from tldw_Server_API.app.core.testing import is_truthy


CONFIG = load_comprehensive_config()
CHAT_CONFIG = dict(CONFIG.items("Chat-Module")) if CONFIG and CONFIG.has_section("Chat-Module") else {}

MAX_TEXT_LENGTH: int = int(CHAT_CONFIG.get('max_text_length_per_message', 400000))
MAX_MESSAGES_PER_REQUEST: int = int(CHAT_CONFIG.get('max_messages_per_request', 1000))
MAX_IMAGES_PER_REQUEST: int = int(CHAT_CONFIG.get('max_images_per_request', 10))

# Priority: env > Chat-Module.chat_save_default/default_save_to_db > Auto-Save.save_character_chats > False
_env_default_save = os.getenv("CHAT_SAVE_DEFAULT") or os.getenv("DEFAULT_CHAT_SAVE")
if _env_default_save is not None:
    DEFAULT_SAVE_TO_DB: bool = is_truthy(_env_default_save)
else:
    default_from_chat_section = None
    if CHAT_CONFIG:
        default_from_chat_section = (
            CHAT_CONFIG.get('chat_save_default') or CHAT_CONFIG.get('default_save_to_db')
        )
    if default_from_chat_section is not None:
        DEFAULT_SAVE_TO_DB = is_truthy(default_from_chat_section)
    else:
        # Fallback to Auto-Save.save_character_chats if available
        auto_save_default = None
        if CONFIG and CONFIG.has_section('Auto-Save'):
            try:
                auto_save_default = CONFIG.get('Auto-Save', 'save_character_chats', fallback=None)
            except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
                auto_save_default = None
        DEFAULT_SAVE_TO_DB = is_truthy(auto_save_default) if auto_save_default is not None else False
