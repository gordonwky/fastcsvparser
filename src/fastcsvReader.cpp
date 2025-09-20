#include "fastcsvReader.hpp"

FastCsvReader::FastCsvReader(const char *filename, const int numRows,
                             const int numCols)
    : filename(filename), num_rows(numRows), num_columns(numCols) {
  fd = open(filename, O_RDONLY);

  if (fd == -1) {
    throw std::runtime_error("Failed to open file");
  }

  struct stat sb;
  if (fstat(fd, &sb) == -1) {
    close(fd);
    throw std::runtime_error("Failed to stat file");
  }
  filesize = sb.st_size;

  data =
      static_cast<char *>(mmap(NULL, filesize, PROT_READ, MAP_PRIVATE, fd, 0));
  if (data == MAP_FAILED) {
    close(fd);
    throw std::runtime_error("mmap failed");
  }
  if (filesize == 0) {
    throw std::runtime_error("File is empty");
  }
  // Pre-allocate if hints provided
  if (numCols > 0)
    headers.reserve(numCols);
  if (numRows > 0 && numCols > 0)
    rows.reserve(numRows * numCols);
  std::string_view view(data, filesize);
  size_t pos_start = 0;
  size_t pos = pos_start;
  bool in_quotes = false;

  for (; pos + 64 <= filesize; pos += 64) {
#ifdef SIMD_NEON
    uint8x16_t b0 = vld1q_u8(reinterpret_cast<const uint8_t *>(&view[pos]));
    uint8x16_t b1 =
        vld1q_u8(reinterpret_cast<const uint8_t *>(&view[pos + 16]));
    uint8x16_t b2 =
        vld1q_u8(reinterpret_cast<const uint8_t *>(&view[pos + 32]));
    uint8x16_t b3 =
        vld1q_u8(reinterpret_cast<const uint8_t *>(&view[pos + 48]));
    uint8x16_t comma = vdupq_n_u8(',');
    uint8x16_t newline = vdupq_n_u8('\n');
    uint8x16_t quote = vdupq_n_u8('"');
    uint8x16_t m0 =
        vorrq_u8(vorrq_u8(vceqq_u8(b0, comma), vceqq_u8(b0, newline)),
                 vceqq_u8(b0, quote));
    uint8x16_t m1 =
        vorrq_u8(vorrq_u8(vceqq_u8(b1, comma), vceqq_u8(b1, newline)),
                 vceqq_u8(b1, quote));
    uint8x16_t m2 =
        vorrq_u8(vorrq_u8(vceqq_u8(b2, comma), vceqq_u8(b2, newline)),
                 vceqq_u8(b2, quote));
    uint8x16_t m3 =
        vorrq_u8(vorrq_u8(vceqq_u8(b3, comma), vceqq_u8(b3, newline)),
                 vceqq_u8(b3, quote));
    uint8_t mask[64];
    vst1q_u8(mask, m0);
    vst1q_u8(mask + 16, m1);
    vst1q_u8(mask + 32, m2);
    vst1q_u8(mask + 48, m3);
#elif defined(SIMD_AVX2)
    __m256i b0 = _mm256_loadu_si256((const __m256i *)&view[pos]);
    __m256i b1 = _mm256_loadu_si256((const __m256i *)&view[pos + 32]);
    __m256i comma = _mm256_set1_epi8(',');
    __m256i newline = _mm256_set1_epi8('\n');
    __m256i quote = _mm256_set1_epi8('"');
    __m256i m0 = _mm256_or_si256(_mm256_cmpeq_epi8(b0, comma),
                                 _mm256_or_si256(_mm256_cmpeq_epi8(b0, newline),
                                                 _mm256_cmpeq_epi8(b0, quote)));
    __m256i m1 = _mm256_or_si256(_mm256_cmpeq_epi8(b1, comma),
                                 _mm256_or_si256(_mm256_cmpeq_epi8(b1, newline),
                                                 _mm256_cmpeq_epi8(b1, quote)));
    uint8_t mask[64];
    _mm256_storeu_si256((__m256i *)mask, m0);
    _mm256_storeu_si256((__m256i *)(mask + 32), m1);
#else
    throw std::runtime_error("No supported SIMD instruction set found.");
#endif

    for (int j = 0; j < 64; ++j) {
      if (mask[j]) {
        char c = view[pos + j];
        if (c == '"') {
          if (in_quotes && view[pos + j + 1] == '"') {
            ++j;
          } else {
            in_quotes = !in_quotes;
          }
        }
        if (c == ',' && !in_quotes) {
          std::string_view field =
              view.substr(pos_start, (pos + j) - pos_start);
          rows.emplace_back(field);
          pos_start = pos + j + 1;
          continue;
        }
        if (c == '\n') {
          if (in_quotes)
            continue;
          std::string_view field =
              view.substr(pos_start, (pos + j) - pos_start);
          rows.emplace_back(field);
          pos_start = pos + j + 1;
          num_rows++;
          if (num_rows == 1) {
            num_columns = rows.size();
          } else if (rows.size() % num_columns != 0) {
            throw std::runtime_error("Inconsistent column count");
          }
          in_quotes = false;
        }
      }
    }
  }

  for (; pos <= filesize; pos++) {
    char c = view[pos];
    if (c == '"') {
      if (in_quotes && view[pos + 1] == '"') {
        pos++;
      } else {
        in_quotes = !in_quotes;
      }
    }
    if (c == ',' && !in_quotes) {
      std::string_view field = view.substr(pos_start, pos - pos_start);
      rows.emplace_back(field);
      pos_start = pos + 1;
      continue;
    }
    if (c == '\n') {
      if (in_quotes)
        continue;
      std::string_view field = view.substr(pos_start, pos - pos_start);
      rows.emplace_back(field);
      pos_start = pos + 1;
      num_rows++;
      if (num_rows == 1) {
        num_columns = rows.size();
      } else if (rows.size() % num_columns != 0) {
        throw std::runtime_error("Inconsistent column count");
      }
      in_quotes = false;
    }
  }

  for (size_t i = 0; i < num_columns; i++) {
    headers.emplace_back(rows[i]);
  }
}

FastCsvReader::FastCsvReader(const char *filename)
    : FastCsvReader(filename, 0, 0) {}

FastCsvReader::FastCsvReader(const FastCsvReader &other)
    : filename(other.filename), data(other.data), filesize(other.filesize),
      fd(other.fd), headers(other.headers), rows(other.rows),
      num_columns(other.num_columns), num_rows(other.num_rows),
      has_header(other.has_header) {}

FastCsvReader::FastCsvReader(FastCsvReader &&other) noexcept
    : filename(std::move(other.filename)), data(other.data),
      filesize(other.filesize), fd(other.fd), headers(std::move(other.headers)),
      rows(std::move(other.rows)), num_columns(other.num_columns),
      num_rows(other.num_rows), has_header(other.has_header) {
  other.data = nullptr;
  other.fd = -1;
}

FastCsvReader &FastCsvReader::operator=(const FastCsvReader &other) {
  if (this != &other) {
    filename = other.filename;
    data = other.data;
    filesize = other.filesize;
    fd = other.fd;
    headers = other.headers;
    rows = other.rows;
    num_columns = other.num_columns;
    num_rows = other.num_rows;
    has_header = other.has_header;
  }
  return *this;
}

FastCsvReader &FastCsvReader::operator=(FastCsvReader &&other) noexcept {
  if (this != &other) {
    filename = std::move(other.filename);
    data = other.data;
    filesize = other.filesize;
    fd = other.fd;
    headers = std::move(other.headers);
    rows = std::move(other.rows);
    num_columns = other.num_columns;
    num_rows = other.num_rows;
    has_header = other.has_header;
    other.data = nullptr;
    other.fd = -1;
  }
  return *this;
}

FastCsvReader::~FastCsvReader() {
  if (data && data != MAP_FAILED)
    munmap(data, filesize);
  if (fd != -1)
    close(fd);
}

void FastCsvReader::print() const {
  int count = 0;
  for (const auto &row : rows) {
    std::cout << row << " ";
    count += 1;
    if (count % num_columns == 0)
      std::cout << "\n";
  }
}
