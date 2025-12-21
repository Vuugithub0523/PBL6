#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Conversation history routes
"""
from flask import Blueprint, render_template, request, jsonify
from flask_login import current_user
from database.models import ConversationHistory
from utils.decorators import login_required, active_required
from datetime import datetime, timedelta

history_bp = Blueprint('history', __name__, url_prefix='/history')


@history_bp.route('/')
@login_required
@active_required
def index():
    """History page with filters"""
    # Get filter parameters
    input_type = request.args.get('type', 'all')
    date_from = request.args.get('from', '')
    date_to = request.args.get('to', '')
    search = request.args.get('search', '')
    page = request.args.get('page', 1, type=int)
    per_page = 20
    
    # Build query
    query = ConversationHistory.query.filter_by(user_id=current_user.id)
    
    # Apply filters
    if input_type != 'all':
        query = query.filter_by(input_type=input_type)
    
    if date_from:
        try:
            date_from_obj = datetime.strptime(date_from, '%Y-%m-%d')
            query = query.filter(ConversationHistory.created_at >= date_from_obj)
        except:
            pass
    
    if date_to:
        try:
            date_to_obj = datetime.strptime(date_to, '%Y-%m-%d') + timedelta(days=1)
            query = query.filter(ConversationHistory.created_at < date_to_obj)
        except:
            pass
    
    if search:
        search_pattern = f'%{search}%'
        query = query.filter(
            (ConversationHistory.raw_text.like(search_pattern)) |
            (ConversationHistory.processed_text.like(search_pattern))
        )
    
    # Order and paginate
    pagination = query.order_by(ConversationHistory.created_at.desc())\
        .paginate(page=page, per_page=per_page, error_out=False)
    
    return render_template('history/index.html',
                         conversations=pagination.items,
                         pagination=pagination,
                         input_type=input_type,
                         date_from=date_from,
                         date_to=date_to,
                         search=search)


@history_bp.route('/export')
@login_required
@active_required
def export():
    """Export history as JSON"""
    conversations = ConversationHistory.query.filter_by(user_id=current_user.id)\
        .order_by(ConversationHistory.created_at.desc())\
        .all()
    
    data = [conv.to_dict() for conv in conversations]
    
    vietnam_time = datetime.utcnow() + timedelta(hours=7)
    return jsonify({
        'user': current_user.username,
        'exported_at': vietnam_time.isoformat(),
        'total': len(data),
        'conversations': data
    })


@history_bp.route('/delete/<int:id>', methods=['POST'])
@login_required
@active_required
def delete(id):
    """Delete a conversation"""
    from database.models import db
    
    conversation = ConversationHistory.query.filter_by(
        id=id,
        user_id=current_user.id
    ).first_or_404()
    
    db.session.delete(conversation)
    db.session.commit()
    
    return jsonify({'success': True})


@history_bp.route('/clear', methods=['POST'])
@login_required
@active_required
def clear_all():
    """Clear all history"""
    from database.models import db
    
    ConversationHistory.query.filter_by(user_id=current_user.id).delete()
    db.session.commit()
    
    return jsonify({'success': True})


@history_bp.route('/api/latest')
@login_required
@active_required
def get_latest():
    """Get latest conversations (for real-time updates)"""
    # Get last check timestamp from query param
    since_str = request.args.get('since', '')
    limit = request.args.get('limit', 10, type=int)
    
    query = ConversationHistory.query.filter_by(user_id=current_user.id)
    
    # Filter by timestamp if provided
    if since_str:
        try:
            since = datetime.fromisoformat(since_str.replace('Z', '+00:00'))
            query = query.filter(ConversationHistory.created_at > since)
        except:
            pass
    
    # Get latest conversations
    conversations = query.order_by(ConversationHistory.created_at.desc())\
        .limit(limit)\
        .all()
    
    vietnam_time = datetime.utcnow() + timedelta(hours=7)
    return jsonify({
        'success': True,
        'count': len(conversations),
        'conversations': [conv.to_dict() for conv in reversed(conversations)],
        'timestamp': vietnam_time.isoformat()
    })