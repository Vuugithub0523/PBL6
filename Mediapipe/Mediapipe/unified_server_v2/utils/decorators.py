#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Custom decorators for authentication and authorization
"""
from functools import wraps
from flask import redirect, url_for, flash, abort, request
from flask_login import current_user


def login_required(f):
    """Decorator to require login"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not current_user.is_authenticated:
            flash('Vui lòng đăng nhập để tiếp tục.', 'warning')
            return redirect(url_for('auth.login', next=request.url))
        return f(*args, **kwargs)
    return decorated_function


def admin_required(f):
    """Decorator to require admin privileges"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not current_user.is_authenticated:
            flash('Vui lòng đăng nhập để tiếp tục.', 'warning')
            return redirect(url_for('auth.login', next=request.url))
        
        if not current_user.is_admin:
            flash('Bạn không có quyền truy cập trang này.', 'danger')
            abort(403)
        
        return f(*args, **kwargs)
    return decorated_function


def active_required(f):
    """Decorator to require active account"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not current_user.is_authenticated:
            flash('Vui lòng đăng nhập để tiếp tục.', 'warning')
            return redirect(url_for('auth.login'))
        
        if not current_user.is_active:
            flash('Tài khoản của bạn đã bị khóa. Vui lòng liên hệ admin.', 'danger')
            return redirect(url_for('auth.logout'))
        
        return f(*args, **kwargs)
    return decorated_function

