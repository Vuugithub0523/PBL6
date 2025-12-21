#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Database Models for Sign Language Recognition System
"""
from datetime import datetime, timedelta
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash

db = SQLAlchemy()


def get_vietnam_time():
    """Get current time in Vietnam timezone (UTC+7)"""
    return datetime.utcnow() + timedelta(hours=7)


class User(UserMixin, db.Model):
    """User model"""
    __tablename__ = 'users'
    
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False, index=True)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    
    # Profile
    full_name = db.Column(db.String(120))
    avatar = db.Column(db.String(255), default='default-avatar.png')
    bio = db.Column(db.Text)
    
    # Role
    is_admin = db.Column(db.Boolean, default=False)
    is_active = db.Column(db.Boolean, default=True)
    
    # API Key for Raspberry Pi
    api_key = db.Column(db.String(64), unique=True, index=True)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=get_vietnam_time)
    last_login = db.Column(db.DateTime)
    
    # Relationships
    conversations = db.relationship('ConversationHistory', backref='user', lazy='dynamic', 
                                   cascade='all, delete-orphan')
    activities = db.relationship('ActivityLog', backref='user', lazy='dynamic',
                                cascade='all, delete-orphan')
    
    def set_password(self, password):
        """Hash and set password"""
        self.password_hash = generate_password_hash(password)
    
    def check_password(self, password):
        """Check password"""
        return check_password_hash(self.password_hash, password)
    
    def generate_api_key(self):
        """Generate unique API key for Raspberry Pi client"""
        import secrets
        self.api_key = secrets.token_urlsafe(32)
        return self.api_key
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            'id': self.id,
            'username': self.username,
            'email': self.email,
            'full_name': self.full_name,
            'avatar': self.avatar,
            'is_admin': self.is_admin,
            'is_active': self.is_active,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'last_login': self.last_login.isoformat() if self.last_login else None
        }
    
    def __repr__(self):
        return f'<User {self.username}>'


class ConversationHistory(db.Model):
    """Conversation history (sign language + speech)"""
    __tablename__ = 'conversation_history'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Content
    input_type = db.Column(db.String(20), nullable=False)  # 'sign' or 'speech'
    raw_text = db.Column(db.Text)  # Text không dấu (sign) hoặc transcription (speech)
    processed_text = db.Column(db.Text)  # Text đã xử lý/có dấu
    
    # Metadata
    confidence = db.Column(db.Float)  # Độ tin cậy (nếu có)
    device_info = db.Column(db.String(255))  # Thông tin thiết bị gửi
    
    # Timestamp
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            'id': self.id,
            'input_type': self.input_type,
            'raw_text': self.raw_text,
            'processed_text': self.processed_text,
            'confidence': self.confidence,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
    
    def __repr__(self):
        return f'<Conversation {self.id} - {self.input_type}>'


class ActivityLog(db.Model):
    """Activity log for tracking user actions"""
    __tablename__ = 'activity_logs'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Activity details
    action = db.Column(db.String(50), nullable=False)  # 'login', 'logout', 'profile_update', etc.
    description = db.Column(db.Text)
    ip_address = db.Column(db.String(45))  # IPv4 or IPv6
    user_agent = db.Column(db.String(255))
    
    # Timestamp
    created_at = db.Column(db.DateTime, default=get_vietnam_time, index=True)
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            'id': self.id,
            'action': self.action,
            'description': self.description,
            'ip_address': self.ip_address,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
    
    def __repr__(self):
        return f'<ActivityLog {self.id} - {self.action}>'


class SystemSettings(db.Model):
    """System settings (key-value pairs)"""
    __tablename__ = 'system_settings'
    
    id = db.Column(db.Integer, primary_key=True)
    key = db.Column(db.String(100), unique=True, nullable=False, index=True)
    value = db.Column(db.Text)
    description = db.Column(db.Text)
    updated_at = db.Column(db.DateTime, default=get_vietnam_time, onupdate=get_vietnam_time)
    
    def __repr__(self):
        return f'<Setting {self.key}>'

