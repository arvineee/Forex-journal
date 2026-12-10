from flask import render_template, request, redirect, url_for, flash, current_app
from flask_login import login_required
from app.admin import admin_bp
from app.admin.decorators import admin_required
from app.models import User, LoginActivity
from app import db
from app.ai.models import SMCSourceDocument, AppSetting
from werkzeug.utils import secure_filename
from pathlib import Path
import os

@admin_bp.route('/users')
@login_required
@admin_required
def users():
    all_users = User.query.order_by(User.created_at.desc()).all()
    return render_template('admin/users.html', users=all_users)

@admin_bp.route('/users/<int:user_id>')
@login_required
@admin_required
def user_detail(user_id):
    user = User.query.get_or_404(user_id)
    logins = user.login_activities.order_by(LoginActivity.login_at.desc()).limit(50).all()
    trade_count = user.trades.count()
    return render_template('admin/user_detail.html', user=user, logins=logins, trade_count=trade_count)



ALLOWED_KNOWLEDGE_EXTENSIONS = {"pdf", "docx"}

def _setting(key, default="false"):
    row = AppSetting.query.filter_by(key=key).first()
    return row.value if row else default

@admin_bp.route('/knowledge', methods=['GET', 'POST'])
@login_required
@admin_required
def knowledge():
    if request.method == 'POST':
        upload = request.files.get('document')
        if not upload or not upload.filename:
            flash('Choose a PDF or DOCX document.', 'warning')
            return redirect(url_for('admin.knowledge'))
        filename = secure_filename(upload.filename)
        ext = Path(filename).suffix.lower().lstrip('.')
        if ext not in ALLOWED_KNOWLEDGE_EXTENSIONS:
            flash('Only PDF and DOCX files are supported.', 'danger')
            return redirect(url_for('admin.knowledge'))
        try:
            raw = upload.read()
            if len(raw) > 15 * 1024 * 1024:
                raise ValueError('File exceeds the 15 MB limit.')
            if ext == 'pdf':
                try:
                    from pypdf import PdfReader
                    import io
                    reader = PdfReader(io.BytesIO(raw))
                    text = '\n'.join(page.extract_text() or '' for page in reader.pages)
                except ImportError:
                    from PyPDF2 import PdfReader
                    import io
                    reader = PdfReader(io.BytesIO(raw))
                    text = '\n'.join(page.extract_text() or '' for page in reader.pages)
            else:
                from docx import Document
                import io
                doc = Document(io.BytesIO(raw))
                text = '\n'.join(par.text for par in doc.paragraphs if par.text.strip())
                for table in doc.tables:
                    text += '\n' + '\n'.join(' | '.join(c.text for c in row.cells) for row in table.rows)
            text = text.strip()
            if len(text) < 80:
                raise ValueError('No usable text found. If this is a scanned PDF, OCR it first and upload the searchable version.')
            db.session.add(SMCSourceDocument(filename=filename, file_type=ext, extracted_text=text))
            db.session.commit()
            flash(f'{filename} processed and added to the SMC knowledge base.', 'success')
        except Exception as exc:
            db.session.rollback()
            current_app.logger.exception('SMC knowledge upload failed')
            flash(f'Could not process document: {exc}', 'danger')
        return redirect(url_for('admin.knowledge'))
    docs = SMCSourceDocument.query.order_by(SMCSourceDocument.uploaded_at.desc()).all()
    return render_template('admin/knowledge.html', documents=docs, demo_enabled=_setting('dummy_data_enabled', 'true') == 'true')

@admin_bp.route('/knowledge/<int:document_id>/delete', methods=['POST'])
@login_required
@admin_required
def delete_knowledge_document(document_id):
    doc = SMCSourceDocument.query.get_or_404(document_id)
    db.session.delete(doc); db.session.commit()
    flash('Knowledge document deleted.', 'success')
    return redirect(url_for('admin.knowledge'))

@admin_bp.route('/settings/dummy-data', methods=['POST'])
@login_required
@admin_required
def toggle_dummy_data():
    enabled = request.form.get('enabled') == 'true'
    row = AppSetting.query.filter_by(key='dummy_data_enabled').first()
    if row is None:
        row = AppSetting(key='dummy_data_enabled', value=str(enabled).lower()); db.session.add(row)
    else:
        row.value = str(enabled).lower()
    db.session.commit()
    flash('Demo data visibility is now ' + ('enabled.' if enabled else 'disabled.'), 'success')
    return redirect(url_for('admin.knowledge'))
