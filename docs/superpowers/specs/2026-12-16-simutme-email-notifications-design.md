# SimuTME CLI email notifications

## Goal

Restore optional completion email notifications for the packaged `simutme`
command. The CLI accepts `--email-config` and follows the VAEDecon email
configuration behavior while keeping notifications optional and nonfatal.

## Scope

- Add an optional `--email-config PATH` argument to `simutme`.
- Read the same YAML fields as VAEDecon: `sender`, `receiver`, `password`,
  `smtp_server`, and optional `smtp_port` (default `465`).
- When no config file is supplied, read `SIMUTME_EMAIL_SENDER`,
  `SIMUTME_EMAIL_RECEIVER`, `SIMUTME_EMAIL_PASSWORD`,
  `SIMUTME_SMTP_SERVER`, and optional `SIMUTME_SMTP_PORT`.
- An explicit YAML file takes precedence over environment variables.
- Validate an explicit email config before starting simulation. Invalid YAML,
  missing required values, unsupported keys, or an invalid SMTP port produce
  an argparse error.
- Send one completion email only after every configured dataset finishes.
  Do not send a completion email if simulation raises an error.
- If no complete email settings are available, skip notification with a
  warning. If SMTP delivery fails, log a warning and preserve the successful
  simulation exit status.
- Keep `--help` and argument validation ahead of imports of the scientific
  simulation stack.
- Add a local example YAML template, usage documentation, and mock-based tests.

## Behavior

The CLI validates command-line arguments and an explicitly selected email
configuration before it starts running datasets. It uses SMTP over SSL and
port `465` by default. Email content identifies SimuTME and the configuration
file used for the run.

Email settings remain optional. Existing invocations that only pass
`--config` behave as before and do not attempt SMTP delivery unless complete
`SIMUTME_EMAIL_*` settings are present. Real credentials stay out of source
code and tracked example files.

## Verification

- `simutme --help` lists `--email-config`; the legacy script and module
  entrypoints accept the same option.
- Valid YAML is loaded, validated, and takes precedence over environment
  values. Invalid YAML and invalid field values fail before simulation starts.
- Environment-only settings can send a completion notification.
- A mocked SMTP server receives one notification after all datasets finish.
- A simulation exception prevents a completion notification.
- SMTP delivery errors do not change the successful simulation exit status.
- Existing CLI behavior without email settings remains unchanged.
