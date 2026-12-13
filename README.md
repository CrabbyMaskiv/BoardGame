# BoardGame

[Kernel](Kernel/README.md) runs the basketball board game and implements its [rules](Kernel/docs/Rulebook.md). [Training](Training/README.md) runs games and trains models through a JSON interface. Keep the two directories side by side. Commit matching changes to the interface and its Python client together.

## Getting started

Install the .NET 8 SDK and Python 3.11 on Windows. Open PowerShell in the repository root and run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r Training/requirements-neural.txt
.\check.ps1
```

## Contributing

Write documentation, comments, and commit messages in English. Start with a clean working tree and branch from the latest `main`. This example updates the Kernel guide. Adjust the paths and commit message to match your changes.

```powershell
git switch main
git pull --ff-only
git switch -c feature/update-rules
# After editing the files
.\check.ps1
git status --short
git add -- Kernel/README.md
git diff --cached
git commit -m "Update the rules guide"
git push -u origin HEAD
```

Open a pull request on GitHub from your branch into `main`. After the merge, switch back to `main` and run `git pull --ff-only`.

## Finding and reverting changes

Find the commit with `git log --oneline --decorate -20` and inspect it with `git show <commit>`. To undo a regular commit already on the main branch, create a branch from the latest `main`, run `git revert <commit>`, test, push, and open a pull request. This preserves the history.

By default, Git tracks the two projects and selected root files. Check `.gitignore` when adding files at the root. Back up personal documents, build products, models, and training output separately.
