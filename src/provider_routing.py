"""OpenRouter provider discovery and interactive routing choices."""

import json
import os
import urllib.error
import urllib.parse
import urllib.request


def _get_json(url, api_key, timeout=30):
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _p50(value):
    if isinstance(value, dict):
        value = value.get("p50")
    return "—" if value in (None, "") else str(value)


def _price(value):
    try:
        return f"${float(value) * 1_000_000:.3f}/M"
    except (TypeError, ValueError):
        return "—"


def provider_options(model, api_key):
    """Fetch provider endpoint metadata for one model.

    OpenRouter exposes latency/throughput/pricing/quantization in endpoint
    metadata and exposes ZDR-compatible endpoints through /endpoints/zdr.
    Data-training policy is reported only when the API supplies it.
    """
    author, slug = model.split("/", 1)
    encoded = f"{urllib.parse.quote(author, safe='')}/{urllib.parse.quote(slug, safe='')}"
    endpoint_url = f"https://openrouter.ai/api/v1/models/{encoded}/endpoints"
    zdr_url = "https://openrouter.ai/api/v1/endpoints/zdr"
    try:
        payload = _get_json(endpoint_url, api_key)
        endpoints = payload.get("data", {}).get("endpoints", [])
        try:
            zdr_payload = _get_json(zdr_url, api_key)
            zdr_keys = {(str(x.get("model_id")), str(x.get("tag"))) for x in zdr_payload.get("data", [])}
        except Exception:
            zdr_keys = set()
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, KeyError) as exc:
        raise RuntimeError(f"could not fetch provider metadata: {exc}") from exc

    options = []
    for endpoint in endpoints:
        tag = endpoint.get("tag") or endpoint.get("provider")
        if not tag:
            continue
        pricing = endpoint.get("pricing", {}) or {}
        data_policy = endpoint.get("data_collection") or endpoint.get("data_policy") or "unknown"
        is_zdr = (model, str(tag)) in zdr_keys
        options.append({
            "tag": str(tag),
            "name": endpoint.get("name") or endpoint.get("provider_name") or str(tag),
            "price": f"{_price(pricing.get('prompt'))}/{_price(pricing.get('completion'))}",
            "quantization": endpoint.get("quantization") or "—",
            "throughput": _p50(endpoint.get("throughput_last_30m")),
            "latency": _p50(endpoint.get("latency_last_30m")),
            "zdr": "yes" if is_zdr else "no",
            "data_policy": str(data_policy),
        })
    return options


def choose_provider_orders(models, api_key, existing=None):
    """Interactively select an ordered, restricted provider fallback list per model."""
    choices = {}
    existing = existing or {}
    for model in dict.fromkeys(models):
        print("\n" + "=" * 120)
        print(f"PROVIDER ROUTING — {model}")
        print("Select providers in fallback order. The selected list is the only list allowed for this model.")
        try:
            options = provider_options(model, api_key)
        except RuntimeError as exc:
            print(f"⚠️ {exc}")
            print("Using OpenRouter default routing for this model.")
            choices[model] = None
            continue
        if not options:
            print("No endpoint metadata returned; using OpenRouter default routing.")
            choices[model] = None
            continue
        print(" #  Provider                         Price (prompt/completion)  Quant  TPS p50  Latency p50  ZDR  Data policy")
        for index, option in enumerate(options, 1):
            print(f" {index:>2}  {option['name'][:32]:<32} {option['price']:<25} {option['quantization']:<6} "
                  f"{option['throughput']:<8} {option['latency']:<12} {option['zdr']:<4} {option['data_policy'][:16]}")
        prior = existing.get(model)
        prior_text = ",".join(prior) if prior else "default"
        while True:
            answer = input(f"Choose provider numbers in order (Enter = {prior_text}, d = default): ").strip().lower()
            if answer in ("", "d", "default"):
                choices[model] = prior
                break
            try:
                indexes = [int(part.strip()) for part in answer.split(",")]
                if not indexes or any(i < 1 or i > len(options) for i in indexes):
                    raise ValueError
                selected = list(dict.fromkeys(options[i - 1]["tag"] for i in indexes))
                choices[model] = selected
                break
            except ValueError:
                print(f"Enter provider numbers 1-{len(options)}, comma-separated, in fallback order.")
    return choices
