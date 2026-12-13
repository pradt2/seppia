# Multi-mode model serving

`seppia serve --multi-mode` starts the HTTP server without opening a model. It reads
`$HOME/.seppia/seppia.json` by default. Override the location with
`--multi-config PATH`.

Each entry requires `name` and `model`. Other keys are `seppia serve` option names
with the leading `--` optional. Scalar values set one option. An array creates one
advertised model per value, and multiple arrays form their Cartesian product.

```json
{
  "models": [
    {
      "name": "Swift",
      "model": "/opt/inference-prod/models/swift-q4-xl.gguf",
      "ctx": [131072, 262144],
      "drafter": ["mtp", "dflash2"],
      "kv-grow": true
    },
    {
      "name": "Swift compact",
      "model": "/opt/inference-prod/models/swift-q4-xl.gguf",
      "ctx": 65536,
      "drafter": "mtp",
      "quant": ["kv=k8v4", "kv=k6v4"]
    }
  ]
}
```

The first entry advertises four variants. To express combinations that are not a
full Cartesian product, make each allowed combination its own entry. Runtime options
are parsed and validated using the same `seppia serve` CLI definitions. Server-wide
options such as host, port, and model ID are passed on the command
line, not in each model entry. JSON booleans work with flags; `false` disables
`vision`, `embed-host`, `kv-grow`, and `structured-outputs` toggles.

Run the server with an API key and a network interface suitable for your environment:

```bash
seppia serve --multi-mode --host 0.0.0.0 --port 8080 --api-key-file /path/to/key
```

At startup, Seppia validates the configuration and advertises all variants at
`GET /v1/models`. Each model has a generated ID, for example
`seppia-swift-262144-mtp-<fingerprint>`, and a display name such as
`Swift · 262K · drafter=mtp`. Treat the returned `id` as opaque: copy it into
`model` on each inference request. A request using an unknown ID returns 404.

```json
{
  "model": "seppia-swift-262144-mtp-<fingerprint>",
  "messages": [{"role": "user", "content": "Hello"}]
}
```

The first request for a configured ID loads that model; a later request for another
ID closes the current model and loads the requested one. The selected model remains
loaded while idle. Requests are serialized across a model change, so the previous
engine is not destroyed while it is serving a request. No model is loaded merely to
answer model discovery. `/health` reports `model: null` and `/v1/stats` reports
`status: idle` until a model has been selected.


## Provider API keys

Use a top-level providers array to expose separate client providers. Each provider
requires a unique name, a unique API key, and a models array. For example:

    {
      "providers": [
        {
          "name": "Qwen4",
          "api-key": "replace-with-a-long-random-key",
          "models": [
            {
              "name": "Unsloth Q4-XL",
              "model": "/models/qwen4-q4xl.gguf",
              "ctx": [262144, 1048576]
            }
          ]
        },
        {
          "name": "Qwen3.8 Flash Next",
          "api-key": "replace-with-a-different-long-random-key",
          "models": [
            {
              "name": "ISTA-DAS IQ3-S",
              "model": "/models/qwen3.8-iq3s.gguf",
              "ctx": [262144, 1048576]
            }
          ]
        }
      ]
    }

Provider names appear as owned_by in model cards. Each API key can discover and
select only that provider's models; using another provider's model ID returns 404.
Provider keys replace any server-wide --api-key or --api-key-file setting. The
config contains credentials directly, so keep it readable only by the service
account. The older models list format remains a single implicit provider and
continues to use the optional server-wide API key.
