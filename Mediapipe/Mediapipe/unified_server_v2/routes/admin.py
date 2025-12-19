#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Admin panel routes
"""
from flask import Blueprint, render_template, request, flash, redirect, url_for, jsonify
from flask_login import current_user
from database.models import db, User, ConversationHistory, ActivityLog
from utils.decorators import admin_required
from utils.helpers import log_activity
from sqlalchemy import func
from datetime import datetime, timedelta

admin_bp = Blueprint('admin', __name__, url_prefix='/admin')


@admin_bp.route('/')
@admin_required
def index():
    """Admin dashboard"""
    # System statistics
    total_users = User.query.count()
    active_users = User.query.filter_by(is_active=True).count()
    admin_users = User.query.filter_by(is_admin=True).count()
    
    total_conversations = ConversationHistory.query.count()
    sign_conversations = ConversationHistory.query.filter_by(input_type='sign').count()
    speech_conversations = ConversationHistory.query.filter_by(input_type='speech').count()
    
    # Recent activity (last 24 hours)
    yesterday = datetime.utcnow() - timedelta(days=1)
    recent_conversations = ConversationHistory.query.filter(
        ConversationHistory.created_at >= yesterday
    ).count()
    
    recent_activities = ActivityLog.query\
        .order_by(ActivityLog.created_at.desc())\
        .limit(10)\
        .all()
    
    # Daily activity chart (last 7 days)
    daily_data = []
    for i in range(6, -1, -1):
        date = datetime.utcnow().date() - timedelta(days=i)
        count = ConversationHistory.query.filter(
            func.date(ConversationHistory.created_at) == date
        ).count()
        daily_data.append({
            'date': date.strftime('%d/%m'),
            'count': count
        })
    
    return render_template('admin/index.html',
                         total_users=total_users,
                         active_users=active_users,
                         admin_users=admin_users,
                         total_conversations=total_conversations,
                         sign_conversations=sign_conversations,
                         speech_conversations=speech_conversations,
                         recent_conversations=recent_conversations,
                         recent_activities=recent_activities,
                         daily_data=daily_data)


@admin_bp.route('/users')
@admin_required
def users():
    """User management"""
    page = request.args.get('page', 1, type=int)
    search = request.args.get('search', '')
    status = request.args.get('status', 'all')
    per_page = 20
    
    # Build query
    query = User.query
    
    if search:
        search_pattern = f'%{search}%'
        query = query.filter(
            (User.username.like(search_pattern)) |
            (User.email.like(search_pattern)) |
            (User.full_name.like(search_pattern))
        )
    
    if status == 'active':
        query = query.filter_by(is_active=True)
    elif status == 'inactive':
        query = query.filter_by(is_active=False)
    elif status == 'admin':
        query = query.filter_by(is_admin=True)
    
    # Paginate
    pagination = query.order_by(User.created_at.desc())\
        .paginate(page=page, per_page=per_page, error_out=False)
    
    return render_template('admin/users.html',
                         users=pagination.items,
                         pagination=pagination,
                         search=search,
                         status=status)


@admin_bp.route('/users/<int:user_id>')
@admin_required
def user_detail(user_id):
    """User detail page"""
    user = User.query.get_or_404(user_id)
    
    # User statistics
    total_conversations = ConversationHistory.query.filter_by(user_id=user_id).count()
    sign_count = ConversationHistory.query.filter_by(user_id=user_id, input_type='sign').count()
    speech_count = ConversationHistory.query.filter_by(user_id=user_id, input_type='speech').count()
    
    # Recent conversations
    recent_conversations = ConversationHistory.query.filter_by(user_id=user_id)\
        .order_by(ConversationHistory.created_at.desc())\
        .limit(10)\
        .all()
    
    # Recent activities
    recent_activities = ActivityLog.query.filter_by(user_id=user_id)\
        .order_by(ActivityLog.created_at.desc())\
        .limit(20)\
        .all()
    
    return render_template('admin/user_detail.html',
                         user=user,
                         total_conversations=total_conversations,
                         sign_count=sign_count,
                         speech_count=speech_count,
                         recent_conversations=recent_conversations,
                         recent_activities=recent_activities)


@admin_bp.route('/users/<int:user_id>/toggle-active', methods=['POST'])
@admin_required
def toggle_user_active(user_id):
    """Toggle user active status"""
    user = User.query.get_or_404(user_id)
    
    if user.id == current_user.id:
        return jsonify({'success': False, 'message': 'Không thể khóa tài khoản của chính mình'}), 400
    
    user.is_active = not user.is_active
    db.session.commit()
    
    action = 'activated' if user.is_active else 'deactivated'
    log_activity(current_user.id, f'user_{action}', f'User {user.username} {action}', request)
    
    return jsonify({'success': True, 'is_active': user.is_active})


@admin_bp.route('/users/<int:user_id>/toggle-admin', methods=['POST'])
@admin_required
def toggle_user_admin(user_id):
    """Toggle user admin status"""
    user = User.query.get_or_404(user_id)
    
    if user.id == current_user.id:
        return jsonify({'success': False, 'message': 'Không thể thay đổi quyền admin của chính mình'}), 400
    
    user.is_admin = not user.is_admin
    db.session.commit()
    
    action = 'granted' if user.is_admin else 'revoked'
    log_activity(current_user.id, f'admin_{action}', f'Admin privileges {action} for {user.username}', request)
    
    return jsonify({'success': True, 'is_admin': user.is_admin})


@admin_bp.route('/users/<int:user_id>/delete', methods=['POST'])
@admin_required
def delete_user(user_id):
    """Delete user"""
    user = User.query.get_or_404(user_id)
    
    if user.id == current_user.id:
        return jsonify({'success': False, 'message': 'Không thể xóa tài khoản của chính mình'}), 400
    
    username = user.username
    db.session.delete(user)
    db.session.commit()
    
    log_activity(current_user.id, 'user_deleted', f'User {username} deleted', request)
    
    flash(f'Đã xóa người dùng {username}', 'success')
    return redirect(url_for('admin.users'))


@admin_bp.route('/users/create', methods=['GET', 'POST'])
@admin_required
def create_user():
    """Create new user"""
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '')
        full_name = request.form.get('full_name', '').strip()
        is_admin = request.form.get('is_admin') == 'on'
        
        # Validation
        if not all([username, email, password]):
            flash('Vui lòng nhập đầy đủ thông tin.', 'warning')
            return render_template('admin/create_user.html')
        
        if User.query.filter_by(username=username).first():
            flash('Tên đăng nhập đã tồn tại.', 'danger')
            return render_template('admin/create_user.html')
        
        if User.query.filter_by(email=email).first():
            flash('Email đã được sử dụng.', 'danger')
            return render_template('admin/create_user.html')
        
        # Create user
        user = User(
            username=username,
            email=email,
            full_name=full_name,
            is_admin=is_admin,
            is_active=True
        )
        user.set_password(password)
        user.generate_api_key()
        
        db.session.add(user)
        db.session.commit()
        
        log_activity(current_user.id, 'user_created', f'Created user {username}', request)
        
        flash(f'Đã tạo người dùng {username}', 'success')
        return redirect(url_for('admin.users'))
    
    return render_template('admin/create_user.html')


@admin_bp.route('/activities')
@admin_required
def activities():
    """Activity log"""
    page = request.args.get('page', 1, type=int)
    user_id = request.args.get('user_id', type=int)
    action = request.args.get('action', '')
    per_page = 50
    
    query = ActivityLog.query
    
    if user_id:
        query = query.filter_by(user_id=user_id)
    
    if action:
        query = query.filter_by(action=action)
    
    pagination = query.order_by(ActivityLog.created_at.desc())\
        .paginate(page=page, per_page=per_page, error_out=False)
    
    return render_template('admin/activities.html',
                         activities=pagination.items,
                         pagination=pagination,
                         user_id=user_id,
                         action=action)

