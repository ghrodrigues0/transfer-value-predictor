"""EUR to USD/GBP for display. All values are stored and modelled in EUR."""
import requests

CURRENCIES = {"EUR": "€", "USD": "$", "GBP": "£"}

# European Central Bank reference rates, via a free API with no key.
RATES_URL = "https://api.frankfurter.dev/v1/latest"

# Used only when the API can't be reached; the app says so when it does.
FALLBACK_RATES = {"EUR": 1.0, "USD": 1.16, "GBP": 0.87}


def parse_rates(payload: dict) -> dict:
    """Rates per 1 EUR from the API's answer; raises ValueError if any is missing or nonsense."""
    if payload.get("base", "EUR") != "EUR":
        raise ValueError(f"unexpected base currency {payload.get('base')}")
    rates = {"EUR": 1.0}
    for code in CURRENCIES:
        if code == "EUR":
            continue
        rate = float(payload["rates"][code])
        if not 0 < rate < 100:
            raise ValueError(f"implausible {code} rate {rate}")
        rates[code] = rate
    return rates


def fetch_rates(timeout: float = 5) -> tuple[dict, str]:
    """(rates per 1 EUR, date of the rates). Raises on any network or format problem."""
    symbols = ",".join(code for code in CURRENCIES if code != "EUR")
    response = requests.get(RATES_URL, params={"base": "EUR", "symbols": symbols}, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    try:
        return parse_rates(payload), str(payload.get("date", ""))
    except (KeyError, TypeError) as exc:
        raise ValueError(f"unexpected answer from {RATES_URL}") from exc


def format_money(amount_eur: float, currency: str, rates: dict) -> str:
    return f"{CURRENCIES[currency]}{amount_eur * rates[currency]:,.0f}"
