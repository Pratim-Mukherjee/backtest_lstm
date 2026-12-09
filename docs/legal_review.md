# Open legal review

**Status: unresolved; no legal opinion obtained.**

Before public release, obtain qualified Indian legal advice on whether showing
named-stock historical prices, even with a delay of at least three months, and
any model-derived market commentary or forecasts could fall under current SEBI
research-analyst, investment-adviser, or finfluencer-related requirements.
The exact classification and obligations depend on the service and its
presentation; this repository does not determine them.

Questions for counsel include:

- Whether displaying named-stock prices and statistical descriptions creates
  registration, disclosure, recordkeeping, or other obligations.
- Whether the NIFTY-only experimental volatility estimate is regulated
  research or a securities recommendation in this context.
- Whether a disclaimer, delayed data, or omission of per-stock forecasts
  changes any applicable obligations.
- Whether the third-party and underlying exchange data may be redistributed
  in a static website.

The release setting in `static/publication-config.json` defaults to enabled:
prices are lagged by at least 93 calendar days and per-stock forecasts are
disabled. The Pages build fails closed if those safeguards are disabled or
weakened. This is a publication precaution, not a legal conclusion or a
substitute for review. The live browser request still reaches the third-party
CSV endpoint; the page filters data before display, but client-side filtering
is not access control.
