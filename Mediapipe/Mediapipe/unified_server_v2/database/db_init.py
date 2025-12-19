#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Database Initialization Script
Run this script to create database tables and default admin account
"""
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from flask import Flask
from database.models import db, User, SystemSettings
from config import Config


def init_database():
    """Initialize database with tables and default data"""
    
    # Create Flask app
    app = Flask(__name__)
    app.config.from_object(Config)
    
    # Initialize extensions
    db.init_app(app)
    Config.init_app(app)
    
    with app.app_context():
        print("🔄 Creating database tables...")
        
        # Drop all tables (careful in production!)
        # db.drop_all()
        
        # Create all tables
        db.create_all()
        print("✅ Database tables created successfully!")
        
        # Check if admin exists
        admin = User.query.filter_by(username=Config.DEFAULT_ADMIN_USERNAME).first()
        
        if not admin:
            print(f"\n🔄 Creating default admin account...")
            admin = User(
                username=Config.DEFAULT_ADMIN_USERNAME,
                email=Config.DEFAULT_ADMIN_EMAIL,
                full_name="Administrator",
                is_admin=True,
                is_active=True
            )
            admin.set_password(Config.DEFAULT_ADMIN_PASSWORD)
            admin.generate_api_key()
            
            db.session.add(admin)
            db.session.commit()
            
            print("✅ Default admin account created!")
            print(f"   Username: {Config.DEFAULT_ADMIN_USERNAME}")
            print(f"   Password: {Config.DEFAULT_ADMIN_PASSWORD}")
            print(f"   API Key: {admin.api_key}")
            print("\n⚠️  IMPORTANT: Change password after first login!")
        else:
            print(f"\n✅ Admin account already exists: {admin.username}")
            if not admin.api_key:
                admin.generate_api_key()
                db.session.commit()
                print(f"   Generated API Key: {admin.api_key}")
        
        # Create default settings
        default_settings = [
            ('system_name', 'Sign Language Recognition System', 'System name'),
            ('maintenance_mode', 'false', 'Enable/disable maintenance mode'),
            ('allow_registration', 'true', 'Allow new user registration'),
        ]
        
        for key, value, desc in default_settings:
            setting = SystemSettings.query.filter_by(key=key).first()
            if not setting:
                setting = SystemSettings(key=key, value=value, description=desc)
                db.session.add(setting)
        
        db.session.commit()
        print("\n✅ Default settings created!")
        
        # Statistics
        user_count = User.query.count()
        print(f"\n📊 Database Statistics:")
        print(f"   Total users: {user_count}")
        
        print("\n🎉 Database initialization complete!")
        print(f"   Database location: {Config.SQLALCHEMY_DATABASE_URI}")


if __name__ == '__main__':
    print("="*70)
    print("DATABASE INITIALIZATION")
    print("="*70)
    init_database()

