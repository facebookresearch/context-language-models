# openresearcher

The search tools used for RL training and for the RL evaluation (Table 2), in the style of the
OpenResearcher training data. The agent gets them as a skill (`SKILL.md`) mounted into its
sandbox, as three commands that share one session:

- `web_search` finds documents and prints numbered results, each with a title and a snippet.
- `web_open` opens a search result or a document by its docid, and scrolls through it.
- `web_find` searches for text inside the opened document.

They use the same retrieval service as the zero-shot tools ([`../search_server.py`](../search_server.py)).
See [`../README.md`](../README.md) for how they compare with the zero-shot tools in [`../acm/`](../acm/).

The code of these tools is not part of this release yet.
