#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Authentication routes: Login, Register, Logout
"""
from flask import Blueprint, render_template, redirect, url_for, flash, request
from flask_login import login_user, logout_user, current_user
from datetime import datetime
from database.models import db, User
from utils.helpers import log_activity, get_client_ip

auth_bp = Blueprint('auth', __name__, url_prefix='/auth')


@auth_bp.route('/login', methods=['GET', 'POST'])
def login():
    """Login page"""
    if current_user.is_authenticated:
        return redirect(url_for('dashboard.index'))
    
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        remember = request.form.get('remember', False)
        
        if not username or not password:
            flash('Vui lòng nhập đầy đủ thông tin.', 'warning')
            return render_template('auth/login.html')
        
        # Find user
        user = User.query.filter_by(username=username).first()
        
        if not user or not user.check_password(password):
            flash('Tên đăng nhập hoặc mật khẩu không đúng.', 'danger')
            log_activity(user.id if user else None, 'login_failed', 
                        f'Failed login attempt for {username}', request)
            return render_template('auth/login.html')
        
        # Check if account is active
        if not user.is_active:
            flash('Tài khoản của bạn đã bị khóa. Vui lòng liên hệ admin.', 'danger')
            return render_template('auth/login.html')
        
        # Login success
        login_user(user, remember=remember)
        user.last_login = datetime.utcnow()
        db.session.commit()
        
        # Log activity
        log_activity(user.id, 'login', 'User logged in', request)
        
        flash(f'Chào mừng trở lại, {user.full_name or user.username}!', 'success')
        
        # Redirect to next page or dashboard
        next_page = request.args.get('next')
        if next_page:
            return redirect(next_page)
        
        return redirect(url_for('dashboard.index'))
    
    return render_template('auth/login.html')


@auth_bp.route('/register', methods=['GET', 'POST'])
def register():
    """Register page"""
    if current_user.is_authenticated:
        return redirect(url_for('dashboard.index'))
    
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')
        full_name = request.form.get('full_name', '').strip()
        
        # Validation
        if not all([username, email, password, confirm_password]):
            flash('Vui lòng nhập đầy đủ thông tin.', 'warning')
            return render_template('auth/register.html')
        
        if password != confirm_password:
            flash('Mật khẩu xác nhận không khớp.', 'danger')
            return render_template('auth/register.html')
        
        if len(password) < 6:
            flash('Mật khẩu phải có ít nhất 6 ký tự.', 'warning')
            return render_template('auth/register.html')
        
        # Check if username exists
        if User.query.filter_by(username=username).first():
            flash('Tên đăng nhập đã tồn tại.', 'danger')
            return render_template('auth/register.html')
        
        # Check if email exists
        if User.query.filter_by(email=email).first():
            flash('Email đã được sử dụng.', 'danger')
            return render_template('auth/register.html')
        
        # Create user
        user = User(
            username=username,
            email=email,
            full_name=full_name,
            is_admin=False,
            is_active=True
        )
        user.set_password(password)
        user.generate_api_key()
        
        db.session.add(user)
        db.session.commit()
        
        # Log activity
        log_activity(user.id, 'register', 'New user registered', request)
        
        flash('Đăng ký thành công! Vui lòng đăng nhập.', 'success')
        return redirect(url_for('auth.login'))
    
    return render_template('auth/register.html')


@auth_bp.route('/logout')
def logout():
    """Logout"""
    if current_user.is_authenticated:
        log_activity(current_user.id, 'logout', 'User logged out', request)
        logout_user()
        flash('Đã đăng xuất thành công.', 'info')
    
    return redirect(url_for('auth.login'))

