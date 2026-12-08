# SMC Knowledge Centre setup

## Dependencies
Install `python-docx` and `pypdf` (or `PyPDF2`):

```bash
pip install python-docx pypdf
```

## Database migration
Run your normal Flask-Migrate workflow after deploying:

```bash
flask db migrate -m "add SMC knowledge and app settings"
flask db upgrade
```

If your deployment does not use Flask-Migrate, ensure `SMCSourceDocument` and `AppSetting` are imported before running `db.create_all()` or create their tables via a migration. Back up the database first.

Admin users can open **SMC Knowledge** from the navigation. Uploaded searchable PDF/DOCX text is stored in the database. The chatbot retrieves matching excerpts for each message and is instructed to separate source evidence from inference. This initial implementation uses keyword retrieval, not model fine-tuning.

The demo toggle stores a persistent application setting. It does not delete demo records. Existing demo-only UI elements or seeded records should be filtered using this setting in the relevant seed/dashboard routes if those are enabled in your deployment.
