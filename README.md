# Emergency-material-scheduling-optimization-model

## Installation et configuration de l'environnement virtuel

Le venv se crée avec le module `venv` de Python (pas avec pip directement) :

```bash
python3 -m venv ems-venv
```

Activation :

```bash
# Linux / macOS
source ems-venv/bin/activate

# Windows (PowerShell)
ems-venv\Scripts\Activate.ps1

# Windows (cmd)
ems-venv\Scripts\activate.bat
```

Puis installation des dépendances avec pip, une fois le venv activé :

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Pour quitter le venv : `deactivate`.

Ajoute `ems-venv/` dans ton `.gitignore` pour ne pas le pousser sur GitHub :

```
ems-venv/
```

Sous Windows, si PowerShell refuse l'activation, lance une fois `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.