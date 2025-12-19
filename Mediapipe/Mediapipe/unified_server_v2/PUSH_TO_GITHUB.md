# 📤 HƯỚNG DẪN PUSH SERVER V2 LÊN GITHUB

## 🎯 Push lên nhánh "Vu"

### Bước 1: Khởi tạo Git (nếu chưa có)

```bash
# Di chuyển đến thư mục gốc project
cd D:/Hoctap/ki1nam4/PBL6/Dataset/D_VSL_Share/D_VSL_Share

# Kiểm tra Git status
git status

# Nếu chưa có git, khởi tạo
# git init
```

### Bước 2: Tạo nhánh mới "Vu"

```bash
# Tạo và chuyển sang nhánh Vu
git checkout -b Vu

# Hoặc nếu nhánh đã có, chỉ cần checkout
# git checkout Vu
```

### Bước 3: Add files mới (unified_server_v2)

```bash
# Add toàn bộ folder unified_server_v2
git add Mediapipe/Mediapipe/unified_server_v2/

# Hoặc add tất cả
git add .

# Kiểm tra files đã add
git status
```

### Bước 4: Commit changes

```bash
git commit -m "feat: Add Sign Language Server v2.0

- Full authentication system (login/register/logout)
- User dashboard with statistics and charts
- Profile management (avatar, password, API key)
- Conversation history with filters
- Sign language guide with alphabet
- Admin panel (user management, activity logs)
- API for Raspberry Pi client
- Vietnamese accent processing
- 22 HTML templates with Bootstrap 5
- Complete documentation"
```

### Bước 5: Push lên GitHub

```bash
# Push nhánh Vu lần đầu
git push -u origin Vu

# Hoặc nếu đã có remote
# git push origin Vu
```

## 🔧 Nếu chưa có remote origin

```bash
# Add remote (thay YOUR_USERNAME và YOUR_REPO)
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git

# Kiểm tra remote
git remote -v

# Sau đó push
git push -u origin Vu
```

## 📋 Checklist trước khi push

### ✅ Files cần push (unified_server_v2/)

- ✅ `app.py`
- ✅ `config.py`
- ✅ `requirements.txt`
- ✅ `README.md`
- ✅ `SETUP_GUIDE.md`
- ✅ `RUN_SERVER.md`
- ✅ `database/` folder
- ✅ `routes/` folder
- ✅ `utils/` folder
- ✅ `templates/` folder (22 files)
- ✅ `static/css/main.css`

### ⚠️ Files KHÔNG nên push

Tạo file `.gitignore` để loại trừ:

```bash
# Tạo .gitignore trong unified_server_v2/
cat > Mediapipe/Mediapipe/unified_server_v2/.gitignore << 'EOF'
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
ENV/

# Database
*.db
*.db-journal
*.sqlite
*.sqlite3

# IDE
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db

# Uploads
static/uploads/
static/images/avatars/*
!static/images/avatars/.gitkeep

# Logs
*.log

# Environment
.env
.env.local

# Models (nếu file quá lớn)
*.tflite
*.pkl
*.pt
*.pth
EOF
```

## 🎯 Lệnh tổng hợp (Copy & Paste)

```bash
# 1. Di chuyển đến thư mục project
cd D:/Hoctap/ki1nam4/PBL6/Dataset/D_VSL_Share/D_VSL_Share

# 2. Tạo .gitignore
cat > Mediapipe/Mediapipe/unified_server_v2/.gitignore << 'EOF'
__pycache__/
*.py[cod]
*.db
*.sqlite
.vscode/
.DS_Store
static/uploads/
*.log
.env
EOF

# 3. Tạo nhánh Vu
git checkout -b Vu

# 4. Add files
git add Mediapipe/Mediapipe/unified_server_v2/

# 5. Commit
git commit -m "feat: Add Sign Language Server v2.0 with full features"

# 6. Push
git push -u origin Vu
```

## 📊 Thống kê code đã tạo

```bash
# Đếm số files
find Mediapipe/Mediapipe/unified_server_v2 -type f | wc -l

# Đếm số dòng code Python
find Mediapipe/Mediapipe/unified_server_v2 -name "*.py" | xargs wc -l

# Đếm số dòng HTML
find Mediapipe/Mediapipe/unified_server_v2 -name "*.html" | xargs wc -l
```

## 🌐 Sau khi push

### Trên GitHub:
1. Truy cập repository của bạn
2. Chuyển sang nhánh "Vu"
3. Tạo Pull Request (nếu muốn merge vào main)
4. Review code
5. Merge khi sẵn sàng

### README trên GitHub sẽ hiển thị:

```markdown
# Sign Language Recognition Server v2.0

Hệ thống server đầy đủ cho nhận dạng ngôn ngữ ký hiệu Việt Nam.

## Features
- ✅ Authentication system
- ✅ User dashboard
- ✅ Admin panel
- ✅ API for Raspberry Pi
- ✅ Vietnamese accent processing

## Quick Start
```bash
pip install -r requirements.txt
python database/db_init.py
python app.py
```

Truy cập: http://localhost:5000
Login: admin / admin123
```

## 🔗 Clone từ GitHub (sau khi push)

```bash
# Clone và checkout nhánh Vu
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO
git checkout Vu

# Cài đặt và chạy
cd Mediapipe/Mediapipe/unified_server_v2
pip install -r requirements.txt
python database/db_init.py
python app.py
```

## ✅ Hoàn tất!

Sau khi chạy các lệnh trên, code của bạn sẽ có trên GitHub nhánh "Vu"!

```
https://github.com/YOUR_USERNAME/YOUR_REPO/tree/Vu
```

