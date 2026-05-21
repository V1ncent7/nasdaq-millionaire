from .provider import LLMProvider
from .claude import ClaudeProvider
from .deepseek import DeepSeekProvider
from .volcengine_llm import VolcengineProvider


def _create_single_provider(provider_name: str, cfg: dict, temperature: float) -> LLMProvider:
    if provider_name == "claude":
        return ClaudeProvider(
            model=cfg["model"],
            max_tokens=cfg["max_tokens"],
            temperature=temperature,
        )
    elif provider_name == "volcengine":
        return VolcengineProvider(
            model=cfg["model"],
            max_tokens=cfg["max_tokens"],
            temperature=temperature,
            endpoint_id=cfg.get("endpoint_id"),
        )
    elif provider_name == "deepseek":
        return DeepSeekProvider(
            model=cfg.get("model", "deepseek-chat"),
            max_tokens=cfg.get("max_tokens", 4096),
            temperature=temperature,
            base_url=cfg.get("base_url"),
        )
    else:
        raise ValueError(f"Unknown LLM provider: {provider_name}")


def create_llm_provider(config: dict) -> LLMProvider:
    """Create the default (quick) LLM provider."""
    llm_cfg = config["llm"]
    provider_name = llm_cfg["provider"]
    temperature = llm_cfg.get("temperature", 0.3)
    cfg = llm_cfg[provider_name]
    return _create_single_provider(provider_name, cfg, temperature)


def create_dual_llm(config: dict) -> tuple[LLMProvider, LLMProvider]:
    """Return (quick_llm, deep_llm) for dual-tier agent strategy.

    If dual_llm is not configured, both return the same provider.
    """
    quick = create_llm_provider(config)

    dual_cfg = config.get("dual_llm")
    if not dual_cfg or not dual_cfg.get("enabled", False):
        return quick, quick

    deep_provider = dual_cfg.get("deep_provider", config["llm"]["provider"])
    temperature = dual_cfg.get("temperature", config["llm"].get("temperature", 0.3))

    # Deep provider can reference a different provider section or override model
    if deep_provider in config["llm"]:
        deep_section = config["llm"][deep_provider].copy()
    else:
        deep_section = config["llm"][config["llm"]["provider"]].copy()

    # Allow overrides from dual_llm config
    if "model" in dual_cfg:
        deep_section["model"] = dual_cfg["model"]
    if "max_tokens" in dual_cfg:
        deep_section["max_tokens"] = dual_cfg["max_tokens"]
    if "endpoint_id" in dual_cfg:
        deep_section["endpoint_id"] = dual_cfg["endpoint_id"]

    deep = _create_single_provider(deep_provider, deep_section, temperature)
    return quick, deep
