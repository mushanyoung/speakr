# Community-1 fork image

The community image builds on Speakr 0.12.0 lite. With
`SPEAKR_COMMUNITY_DIARIZATION=true` and `TRANSCRIPTION_MODEL=gpt-transcribe`,
it sends audio to a separately hosted Community-1 diarization service,
extracts CAM++ speaker embeddings locally, and transcribes speaker turns
through the OpenAI connector. The service listens on
`host.docker.internal:18991` and authenticates with the read-only file
`/run/secrets/speakr-community-token`.

`SPEAKR_PINYIN_MODEL` enables Chinese personal-name normalization.
An optional UTF-8 roster can be mounted read-only at
`/data/instance/name_roster.txt`. Each line contains a preferred name
followed by aliases, with spaces in a name enclosed in double quotes.
Roster entries are applied only when present in the recording's hotwords.

The `community-production` branch publishes the arm64 image to GHCR using
`Dockerfile.community`. It also includes the summary-context change proposed
upstream. The fork image's changes are based on that PR branch.
