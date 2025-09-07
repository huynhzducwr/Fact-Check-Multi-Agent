# 1.	Tên đề tài: NGHIÊN CỨU ĐA TÁC NHÂN CHO XÁC THỰC THÔNG TIN

Đa tác nhân (Multi Agent): Gồm nhiều tác nhân (agents) hoạt động độc lập hoặc phối hợp với nhau
Tác nhân ở đây (AI agent): thu thập thông tin => phân tích dữ liệu => ra quyết định => cho ta 1 câu trả lời
 Ví dụ 1: AI xác thực tin tức
Tác nhân A: Quét nội dung bài viết và phân tích ngữ nghĩa (sử dụng NLP - xử lý ngôn ngữ tự nhiên).

Tác nhân B: So sánh thông tin với các nguồn tin uy tín (báo chính thống, dữ liệu chính phủ...).

Tác nhân C: Phân tích lịch sử tài khoản người đăng để xem họ có thường xuyên đăng tin sai không.

# LLM là gì
LLM gọi đơn giản là mấy con chat AI như CHATGPT, Germini,..

# Chiến lược tranh luận đa tác nhân
Mỗi tác nhân sẽ đưa ra ý kiến, lập luận riêng.

Các tác nhân có thể phản biện lẫn nhau, trình bày bằng chứng, đặt câu hỏi chéo.

Sau một số vòng tranh luận, tổng hợp kết quả hoặc chọn quan điểm hợp lý nhất để xác thực thông tin.

# Prompting
Prompting là hành động đưa ra 1 input( đầu vào ) để LLM tạo ra phản hồi
Prompt đơn giản:

“Xác thực thông tin này: ‘Uống nước chanh giúp trị ung thư’”

# Phương pháp prompting đơn tác nhân
là phương pháp chỉ có 1 AI agent (Chatgpt) nhận prompt và tự xử lý toàn bộ quá trình xác thực thông tin

