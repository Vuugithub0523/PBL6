#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dashboard routes
"""
from flask import Blueprint, render_template
from flask_login import current_user
from utils.decorators import login_required, active_required
from database.models import ConversationHistory, ActivityLog
from sqlalchemy import func
from datetime import datetime, timedelta

dashboard_bp = Blueprint('dashboard', __name__, url_prefix='/dashboard')


@dashboard_bp.route('/')
@login_required
@active_required
def index():
    """Main dashboard"""
    user_id = current_user.id
    
    # Get statistics
    total_conversations = ConversationHistory.query.filter_by(user_id=user_id).count()
    sign_count = ConversationHistory.query.filter_by(user_id=user_id, input_type='sign').count()
    speech_count = ConversationHistory.query.filter_by(user_id=user_id, input_type='speech').count()
    
    # Recent conversations (last 7 days)
    week_ago = datetime.utcnow() - timedelta(days=7)
    recent_count = ConversationHistory.query.filter(
        ConversationHistory.user_id == user_id,
        ConversationHistory.created_at >= week_ago
    ).count()
    
    # Get latest conversations
    latest_conversations = ConversationHistory.query.filter_by(user_id=user_id)\
        .order_by(ConversationHistory.created_at.desc())\
        .limit(10)\
        .all()
    
    # Get daily activity data for chart (last 7 days)
    daily_data = []
    for i in range(6, -1, -1):
        date = datetime.utcnow().date() - timedelta(days=i)
        count = ConversationHistory.query.filter(
            ConversationHistory.user_id == user_id,
            func.date(ConversationHistory.created_at) == date
        ).count()
        daily_data.append({
            'date': date.strftime('%d/%m'),
            'count': count
        })
    
    # Recent activities
    recent_activities = ActivityLog.query.filter_by(user_id=user_id)\
        .order_by(ActivityLog.created_at.desc())\
        .limit(5)\
        .all()
    
    return render_template('dashboard/index.html',
                         total_conversations=total_conversations,
                         sign_count=sign_count,
                         speech_count=speech_count,
                         recent_count=recent_count,
                         latest_conversations=latest_conversations,
                         daily_data=daily_data,
                         recent_activities=recent_activities)

