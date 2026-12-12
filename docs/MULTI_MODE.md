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
options such as host, port, authentication, and model ID are passed on the command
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
