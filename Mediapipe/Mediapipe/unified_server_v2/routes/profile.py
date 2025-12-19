#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Profile management routes
"""
from flask import Blueprint, render_template, redirect, url_for, flash, request
from flask_login import current_user
from werkzeug.utils import secure_filename
from database.models import db
from utils.decorators import login_required, active_required
from utils.helpers import save_avatar, log_activity

profile_bp = Blueprint('profile', __name__, url_prefix='/profile')


@profile_bp.route('/')
@login_required
@active_required
def index():
    """Profile page"""
    return render_template('profile/index.html')


@profile_bp.route('/edit', methods=['GET', 'POST'])
@login_required
@active_required
def edit():
    """Edit profile"""
    if request.method == 'POST':
        full_name = request.form.get('full_name', '').strip()
        email = request.form.get('email', '').strip()
        bio = request.form.get('bio', '').strip()
        
        # Update profile
        if full_name:
            current_user.full_name = full_name
        
        if email and email != current_user.email:
            # Check if email exists
            from database.models import User
            if User.query.filter_by(email=email).first():
                flash('Email đã được sử dụng.', 'danger')
                return render_template('profile/edit.html')
            current_user.email = email
        
        current_user.bio = bio
        
        # Handle avatar upload
        if 'avatar' in request.files:
            file = request.files['avatar']
            if file and file.filename:
                filename = save_avatar(file, current_user.id)
                if filename:
                    current_user.avatar = filename
                else:
                    flash('Không thể upload avatar. Vui lòng thử lại.', 'warning')
        
        db.session.commit()
        log_activity(current_user.id, 'profile_update', 'Profile updated', request)
        
        flash('Cập nhật thông tin thành công!', 'success')
        return redirect(url_for('profile.index'))
    
    return render_template('profile/edit.html')


@profile_bp.route('/change-password', methods=['GET', 'POST'])
@login_required
@active_required
def change_password():
    """Change password"""
    if request.method == 'POST':
        current_password = request.form.get('current_password', '')
        new_password = request.form.get('new_password', '')
        confirm_password = request.form.get('confirm_password', '')
        
        # Validate
        if not current_user.check_password(current_password):
            flash('Mật khẩu hiện tại không đúng.', 'danger')
            return render_template('profile/change_password.html')
        
        if len(new_password) < 6:
            flash('Mật khẩu mới phải có ít nhất 6 ký tự.', 'warning')
            return render_template('profile/change_password.html')
        
        if new_password != confirm_password:
            flash('Mật khẩu xác nhận không khớp.', 'danger')
            return render_template('profile/change_password.html')
        
        # Update password
        current_user.set_password(new_password)
        db.session.commit()
        
        log_activity(current_user.id, 'password_change', 'Password changed', request)
        flash('Đổi mật khẩu thành công!', 'success')
        
        return redirect(url_for('profile.index'))
    
    return render_template('profile/change_password.html')


@profile_bp.route('/api-key')
@login_required
@active_required
def api_key():
    """View/regenerate API key"""
    return render_template('profile/api_key.html')


@profile_bp.route('/api-key/regenerate', methods=['POST'])
@login_required
@active_required
def regenerate_api_key():
    """Regenerate API key"""
    current_user.generate_api_key()
    db.session.commit()
    
    log_activity(current_user.id, 'api_key_regenerate', 'API key regenerated', request)
    flash('API key mới đã được tạo!', 'success')
    
    return redirect(url_for('profile.api_key'))

