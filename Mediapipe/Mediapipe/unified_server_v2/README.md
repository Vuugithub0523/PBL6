# 🎯 Sign Language Recognition Server v2.0

Hệ thống server đầy đủ cho nhận dạng ngôn ngữ ký hiệu Việt Nam với quản lý người dùng, lịch sử trò chuyện và panel admin.

## 📋 Tính năng

### 👤 User Features
- ✅ Đăng ký/Đăng nhập/Đăng xuất
- ✅ Dashboard cá nhân với thống kê
- ✅ Xem lịch sử trò chuyện (sign + speech)
- ✅ Quản lý profile (avatar, thông tin, mật khẩu)
- ✅ API key cho Raspberry Pi client
- ✅ Hướng dẫn sử dụng với bảng chữ cái

### 👨‍💼 Admin Features
- ✅ Dashboard admin với thống kê hệ thống
- ✅ Quản lý users (thêm, sửa, xóa, khóa)
- ✅ Xem lịch sử hoạt động của users
- ✅ Xem chi tiết từng user

### 🔌 API Features
- ✅ `/api/sign` - Nhận text từ sign language
- ✅ `/api/speech` - Nhận text từ speech-to-text
- ✅ `/api/history` - Lấy lịch sử
- ✅ Authentication với API key

## 🛠️ Stack công nghệ

- **Backend**: Flask, Flask-Login, Flask-SQLAlchemy, Flask-Bcrypt
- **Database**: SQLite (có thể chuyển sang PostgreSQL/MySQL)
- **AI**: Transformers (Vietnamese accent model)
- **Frontend**: HTML5, Jinja2, Bootstrap 5, JavaScript

## 📦 Cài đặt

### 1. Clone/Setup

```bash
cd unified_server_v2
```

### 2. Cài đặt dependencies

```bash
pip install -r requirements.txt
```

### 3. Khởi tạo database

```bash
python database/db_init.py
```

Output:
```
✅ Database tables created successfully!
✅ Default admin account created!
   Username: admin
   Password: admin123
   API Key: [your-api-key-here]

⚠️  IMPORTANT: Change password after first login!
```

### 4. Chạy server

```bash
python app.py
```

Server sẽ chạy tại: `http://192.168.10.34:5000`

## 🚀 Quick Start

### 1. Đăng nhập lần đầu

- Truy cập: `http://192.168.10.34:5000`
- Username: `admin`
- Password: `admin123`
- **ĐỔI MẬT KHẨU NGAY** tại Profile → Change Password

### 2. Tạo user mới

**Cách 1: Qua Admin Panel**
- Admin Panel → Users → Create New User

**Cách 2: Đăng ký trực tiếp**
- Click "Đăng ký" trên trang login

### 3. Lấy API key

- Profile → API Key
- Copy API key để cấu hình Raspberry Pi client

### 4. Cấu hình Raspberry Pi Client

Cập nhật `client_pi_full.py`:

```python
python client_pi_full.py \
    --server-host 192.168.10.34 \
    --server-port 5000 \
    --api-key YOUR_API_KEY_HERE
```

## 📁 Cấu trúc thư mục

```
unified_server_v2/
├── app.py                      # Main application
├── config.py                   # Configuration
├── requirements.txt
├── database/
│   ├── models.py              # Database models
│   └── db_init.py             # Database initialization
├── routes/
│   ├── auth.py                # Login/Register/Logout
│   ├── dashboard.py           # User dashboard
│   ├── profile.py             # Profile management
│   ├── history.py             # Conversation history
│   ├── guide.py               # User guide
│   ├── admin.py               # Admin panel
│   └── api.py                 # API for Pi client
├── utils/
│   ├── decorators.py          # @login_required, @admin_required
│   └── helpers.py             # Helper functions
├── static/
│   ├── css/                   # CSS files (empty for customization)
│   ├── js/                    # JavaScript files
│   ├── images/
│   │   ├── avatars/           # User avatars
│   │   └── guide/             # Sign language guide images
│   └── uploads/               # Uploaded files
└── templates/                 # HTML templates
    ├── base.html
    ├── auth/
    ├── dashboard/
    ├── profile/
    ├── history/
    ├── guide/
    └── admin/
```

## 🔐 API Documentation

### Authentication

Tất cả API requests cần header:
```
X-API-Key: your-api-key-here
```

### Endpoints

#### 1. Upload Sign Language Text

```bash
POST /api/sign
Content-Type: application/json
X-API-Key: your-api-key

{
  "text": "xin chao"
}
```

Response:
```json
{
  "status": "success",
  "type": "sign",
  "text": "xin chao",
  "processed": "Xin chào.",
  "id": 123
}
```

#### 2. Upload Speech Text

```bash
POST /api/speech
Content-Type: application/json
X-API-Key: your-api-key

{
  "text": "Xin chào các bạn"
}
```

Response:
```json
{
  "status": "success",
  "type": "speech",
  "text": "Xin chào các bạn",
  "processed": "Xin chào các bạn",
  "id": 124
}
```

#### 3. Get History

```bash
GET /api/history?limit=50&type=all
X-API-Key: your-api-key
```

Response:
```json
{
  "status": "success",
  "total": 50,
  "conversations": [...]
}
```

## 👥 User Roles

### Admin
- Full access to all features
- User management
- Activity logs
- System statistics

### User
- Personal dashboard
- Conversation history
- Profile management
- Guide access

## 🎨 Customization

### CSS Styling

CSS files trong `static/css/` được để trống để bạn tự customiz:

- `main.css` - Main styles
- `auth.css` - Login/Register pages
- `admin.css` - Admin panel styles

### Sign Language Guide Images

Thêm ảnh hướng dẫn vào `static/images/guide/`:
- a.jpg, b.jpg, c.jpg, ... (tên file theo chữ cái)

## 🔧 Advanced Configuration

### Chuyển sang PostgreSQL

Sửa trong `config.py`:

```python
SQLALCHEMY_DATABASE_URI = 'postgresql://user:pass@localhost/dbname'
```

### Enable HTTPS

```python
SESSION_COOKIE_SECURE = True
```

### Change Secret Key

```python
SECRET_KEY = 'your-super-secret-key-here'
```

## 📊 Database Schema

### Users Table
- id, username, email, password_hash
- full_name, avatar, bio
- is_admin, is_active
- api_key
- created_at, last_login

### ConversationHistory Table
- id, user_id
- input_type (sign/speech)
- raw_text, processed_text
- confidence, device_info
- created_at

### ActivityLog Table
- id, user_id
- action, description
- ip_address, user_agent
- created_at

## 🐛 Troubleshooting

### Database errors

```bash
# Xóa database cũ và tạo lại
rm sign_language.db
python database/db_init.py
```

### Port already in use

```python
# Trong app.py, đổi port:
app.run(host='0.0.0.0', port=5001)
```

### Accent model not loading

```bash
# Download model manually
huggingface-cli download peterhung/vietnamese-accent-marker-xlm-roberta
```

## 📝 TODO / Roadmap

- [ ] Email verification
- [ ] Password reset via email
- [ ] Export history to PDF
- [ ] Real-time notifications
- [ ] Multi-language support
- [ ] Docker deployment

## 📞 Support

Nếu có vấn đề, tạo issue hoặc liên hệ admin.

## 📄 License

MIT License

---

**🎉 Chúc bạn sử dụng hệ thống thành công!**

