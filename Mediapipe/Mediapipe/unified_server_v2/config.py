#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Configuration file for Sign Language Recognition Server
"""
import os
from datetime import timedelta

# Base directory
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

class Config:
    """Base configuration"""
    
    # Secret key for session management (change in production!)
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key-change-in-production'
    
    # Database
    SQLALCHEMY_DATABASE_URI = os.environ.get('DATABASE_URL') or \
        f'sqlite:///{os.path.join(BASE_DIR, "sign_language.db")}'
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    
    # Session
    PERMANENT_SESSION_LIFETIME = timedelta(days=7)
    SESSION_COOKIE_SECURE = False  # Set True in production with HTTPS
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = 'Lax'
    
    # File uploads
    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
    AVATAR_FOLDER = os.path.join(BASE_DIR, 'static', 'images', 'avatars')
    GUIDE_FOLDER = os.path.join(BASE_DIR, 'static', 'images', 'guide')
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
    
    # History files
    SPEECH_FOLDER = os.path.join(UPLOAD_FOLDER, 'speech')
    SIGN_FOLDER = os.path.join(UPLOAD_FOLDER, 'sign')
    
    # Vietnamese accent model
    ACCENT_MODEL_PATH = "peterhung/vietnamese-accent-marker-xlm-roberta"
    ACCENT_TAGS_FILE = os.path.join(BASE_DIR, "selected_tags_names.txt")
    
    # Pagination
    ITEMS_PER_PAGE = 20
    
    # Admin credentials (first time setup)
    DEFAULT_ADMIN_USERNAME = "admin"
    DEFAULT_ADMIN_PASSWORD = "admin123"  # Change after first login!
    DEFAULT_ADMIN_EMAIL = "admin@signlanguage.com"
    
    @staticmethod
    def init_app(app):
        """Initialize application configuration"""
        # Create necessary directories
        os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
        os.makedirs(Config.AVATAR_FOLDER, exist_ok=True)
        os.makedirs(Config.GUIDE_FOLDER, exist_ok=True)
        os.makedirs(Config.SPEECH_FOLDER, exist_ok=True)
        os.makedirs(Config.SIGN_FOLDER, exist_ok=True)

