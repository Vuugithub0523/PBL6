#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Helper functions for the application
"""
import os
import secrets
from datetime import datetime
from werkzeug.utils import secure_filename
from PIL import Image
from flask import current_app
from database.models import db, ActivityLog


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in current_app.config['ALLOWED_EXTENSIONS']


def save_avatar(file, user_id):
    """Save and resize avatar image"""
    if file and allowed_file(file.filename):
        # Generate unique filename
        ext = file.filename.rsplit('.', 1)[1].lower()
        filename = f"avatar_{user_id}_{secrets.token_hex(8)}.{ext}"
        filepath = os.path.join(current_app.config['AVATAR_FOLDER'], filename)
        
        # Open and resize image
        img = Image.open(file)
        
        # Convert RGBA to RGB if necessary
        if img.mode in ('RGBA', 'LA', 'P'):
            background = Image.new('RGB', img.size, (255, 255, 255))
            background.paste(img, mask=img.split()[-1] if img.mode == 'RGBA' else None)
            img = background
        
        # Resize to 300x300
        img.thumbnail((300, 300), Image.Resampling.LANCZOS)
        
        # Save
        img.save(filepath, quality=85, optimize=True)
        
        return filename
    
    return None


def log_activity(user_id, action, description=None, request=None):
    """Log user activity"""
    try:
        activity = ActivityLog(
            user_id=user_id,
            action=action,
            description=description,
            ip_address=request.remote_addr if request else None,
            user_agent=request.user_agent.string if request else None
        )
        db.session.add(activity)
        db.session.commit()
    except Exception as e:
        print(f"Error logging activity: {e}")
        db.session.rollback()


def format_datetime(dt):
    """Format datetime for display"""
    if not dt:
        return ""
    
    now = datetime.utcnow()
    diff = now - dt
    
    if diff.days == 0:
        if diff.seconds < 60:
            return "Vừa xong"
        elif diff.seconds < 3600:
            minutes = diff.seconds // 60
            return f"{minutes} phút trước"
        else:
            hours = diff.seconds // 3600
            return f"{hours} giờ trước"
    elif diff.days == 1:
        return "Hôm qua"
    elif diff.days < 7:
        return f"{diff.days} ngày trước"
    else:
        return dt.strftime("%d/%m/%Y %H:%M")


def get_client_ip(request):
    """Get real client IP (handle proxies)"""
    if request.headers.get('X-Forwarded-For'):
        return request.headers.get('X-Forwarded-For').split(',')[0]
    return request.remote_addr

