# CPU CI template

`github-actions.yml.example` is an inactive template for the locally validated
CPU test workflow. The current GitHub OAuth credential can push repository code
but lacks `workflow` scope, so GitHub rejected creation of an active workflow.
No Actions workflow was installed by this release.

After an owner configures a credential with the appropriate workflow permission,
copy the reviewed template to `.github/workflows/ci.yml`. Until then use the
documented local CPU test command. This template is not executed by GitHub.
