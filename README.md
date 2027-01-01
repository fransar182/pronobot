# pronobot

A hobby forecasting bot for the Metaculus FutureEval tournaments. It is built and run by one person, without company resources, and the code was written with the help of AI.

## How it works

1. Looks for open questions that it has not answered.
2. Research: a small model chooses lookups in up to three rounds. Sources: the page named in the question, web search, news headlines, Wikipedia, economic series from FRED, CoinGecko and public prediction markets.
3. Forecast: up to five Gemini models read the same evidence and answer separately.
4. Combination: weighted average of log odds for yes/no questions, and of probabilities or curves for the rest.
5. Checks that the question is still open and sends one forecast with a private comment.

No person sees or changes a forecast. If fewer than two models answer, nothing is sent.

## Settings

Repository secrets: `METACULUS_TOKEN` and `GEMINI_API_KEY` (required), `TAVILY_API_KEY` and `ASKNEWS_API_KEY` (optional).
Repository variable: `TOURNAMENTS` (optional, separated by commas).

Workflows: **Test** answers up to four questions of the unscored test area. **Forecast** runs by itself.
