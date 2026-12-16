# Community-1 fork image

The community image builds the checked-out Speakr source in lite mode. With
`SPEAKR_COMMUNITY_DIARIZATION=true` and `TRANSCRIPTION_MODEL=gpt-transcribe`,
it sends audio to a separately hosted Community-1 diarization service,
then transcribes speaker turns through the OpenAI connector. The service
listens on `host.docker.internal:18991` and authenticates with the read-only file
`/run/secrets/speakr-community-token`.

For Auto, the connector defaults to Chinese and English when no language
hints are configured. A saved list replaces that default, an empty list
leaves detection to the provider, and a selected language takes priority.

## Voice profiles since v0.12.4

Enable **Local speaker embeddings** in System settings to compute CAM++
vectors for saved recordings. Speakr ships the model and selects clean
speech after transcription. The connector only returns speaker turns, so
the switch also applies to Community-1 and incognito creates no vectors.

Earlier community images stored CAM++ vectors as backend vectors. Speakr
keeps them separate from the new local space. Before migrating existing
profiles, back up the database and check the old model digest and reference
clip against the local extractor. Dimensions alone cannot establish that
the two spaces are compatible.

## Names and account corrections

For both plain and diarized transcripts, Chinese personal-name recognition
uses Speakr's **Text** model, including its endpoint, credentials and request
settings. Changing the Text assignment also changes the model for the next
recording. The model receives batches of Chinese transcript text and matching
roster candidates. Speakr verifies the spelling and occurrence locally before
applying each pinyin edit. English-only batches skip the model.
Speakr then applies the owner's automatic transcript corrections once to
the final saved transcript. The correction count covers those rules only.

Usage counts toward the recording owner's text budget as
`pinyin_normalization`. If the model is unset, unavailable, over budget or
returns unusable output, Speakr keeps the affected text with explicit
aliases applied.

An optional UTF-8 roster can be mounted read-only at
`/data/instance/name_roster.txt`. Each line contains a preferred name
followed by aliases, with spaces in a name enclosed in double quotes.
Roster entries are applied only when present in the recording's hotwords.

## Publishing

The `community-production` branch publishes the arm64 `community` target from
`Dockerfile` to GHCR. Each build publishes `community-latest` and a
`community-<commit SHA>` tag that a deployment can pin.
