# Local sitrep demo

The fieldroom reads completed reports from `runs/sitreps/`. Dataset replay alone
does not generate a report. The local demo uses the existing CrisisMMD classifier,
real cached-image provenance, same-model packets, MiniLM grouping, local Qwen and
all five verifier gates. It does not train or score the official test selectors.

From the repository root in PowerShell, with Ollama running and
`qwen2.5:7b-instruct` downloaded:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_local_sitrep.py --generate
```

The default is the first Maria collection day. `--event` and `--day YYYY-MM-DD`
select a different scope. Each model/event output is immutable once completed;
use a separate model run for a different window of an already published event.
Omit `--generate` to prepare evidence without an LLM call. Preparation artifacts
remain under ignored `runs/local-generation/`; completed sitreps are discovered
by the website after restarting `maledis-app`.

This is a demonstration, not the LOEO study: classifier calibration and provenance
threshold tuning are pending. Disaster type is unavailable in the CIB-free model.
Packets have empty explanation evidence and null captions, stated in the report
metadata. Generated claims are checked against cited text and labels; rejected
claims remain visible. No human audit has been completed. A high automatic
verification rate establishes neither truth nor research completion.

The runtime uses Ollama's native Windows installation described in the
[official Windows guide](https://docs.ollama.com/windows). Model downloads larger
than 1 GB require permission under specification §0.4. The user authorized these
downloads for this setup.
