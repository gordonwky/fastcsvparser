#include <chrono>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#ifdef __ARM_NEON
#include <arm_neon.h>
#define SIMD_NEON
#elif defined(__AVX2__)
#include <immintrin.h>
#define SIMD_AVX2
#else
#error "No supported SIMD instruction set found."
#endif

// a FastCSVreader using memory-mapped with SIMD
class FastCsvReader {
private:
  std::string filename;
  char *data = nullptr;
  size_t filesize = 0;
  int fd = -1;
  std::vector<std::string_view> headers;
  std::vector<std::string_view>
      rows; // store rows as string view with flattened data
  size_t num_columns = 0;
  size_t num_rows = 0;
  bool has_header = true;

public:
  // Constructor
  FastCsvReader(const char *filename) : filename(filename) {
    // Open file
    fd = open(filename, O_RDONLY); // read-only mode
    if (fd == -1) {
      throw std::runtime_error("Failed to open file");
    }
    // Get file size
    struct stat sb;
    if (fstat(fd, &sb) == -1) {
      close(fd);
      throw std::runtime_error("Failed to stat file");
    }
    filesize = sb.st_size;
    // Memory map the fil
    data = static_cast<char *>(
        mmap(NULL, filesize, PROT_READ, MAP_PRIVATE, fd, 0));
    if (data == MAP_FAILED) {
      close(fd);
      throw std::runtime_error("mmap failed");
    }
    if (filesize == 0) {
      throw std::runtime_error("File is empty");
    }
    // assume has_header
    // parse the data with SIMD
    std::string_view view(data, filesize);
    size_t pos_start = 0;
    size_t pos = pos_start;
    // check double quote
    size_t double_quote = 0;
    size_t columns_check = 0;
    bool in_quotes = false;
    for (; pos + 64 <= filesize; pos += 64) {
      // in total 64 byte with 4 registers
#ifdef SIMD_NEON
      uint8x16_t b0 = vld1q_u8(reinterpret_cast<const uint8_t *>(&view[pos]));
      uint8x16_t b1 =
          vld1q_u8(reinterpret_cast<const uint8_t *>(&view[pos + 16]));
      uint8x16_t b2 =
          vld1q_u8(reinterpret_cast<const uint8_t *>(&view[pos + 32]));
      uint8x16_t b3 =
          vld1q_u8(reinterpret_cast<const uint8_t *>(&view[pos + 48]));
      // Define constants for delimiters
      uint8x16_t comma = vdupq_n_u8(',');
      uint8x16_t newline = vdupq_n_u8('\n');
      uint8x16_t quote = vdupq_n_u8('"');
      // Create masks for delimiters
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
      __m256i m0 =
          _mm256_or_si256(_mm256_cmpeq_epi8(b0, comma),
                          _mm256_or_si256(_mm256_cmpeq_epi8(b0, newline),
                                          _mm256_cmpeq_epi8(b0, quote)));
      __m256i m1 =
          _mm256_or_si256(_mm256_cmpeq_epi8(b1, comma),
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
            // Check for escaped quote
            if (in_quotes && view[pos + j + 1] == '"') {
              ++j; // skip next quote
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
            if (in_quotes) {
              // newline inside field
              continue;
            }
            // last field
            std::string_view field =
                view.substr(pos_start, (pos + j) - pos_start);
            rows.emplace_back(field);
            pos_start = pos + j + 1;

            // row complete
            num_rows++;
            if (num_rows == 1) {
              num_columns = rows.size();
            } else if (rows.size() % num_columns != 0) {
              throw std::runtime_error("Inconsistent column count");
            }

            in_quotes = false; // Reset for next line
          }
        }
      }
    }
    // process the last byte left
    for (pos; pos <= filesize; pos++) {
      char c = view[pos];
      if (c == '"') {
        // Check for escaped quote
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
        if (in_quotes) {
          // newline inside field
          continue;
        }
        // last field
        std::string_view field = view.substr(pos_start, pos - pos_start);
        rows.emplace_back(field);
        pos_start = pos + 1;

        // row complete
        num_rows++;
        if (num_rows == 1) {
          num_columns = rows.size();
        } else if (rows.size() % num_columns != 0) {
          throw std::runtime_error("Inconsistent column count");
        }

        in_quotes = false; // Reset for next line
      }
    }
  }
  // copy constructor
  FastCsvReader(const FastCsvReader &other)
      : filename(other.filename), data(other.data), filesize(other.filesize),
        fd(other.fd), headers(other.headers), rows(other.rows),
        num_columns(other.num_columns), num_rows(other.num_rows),
        has_header(other.has_header) {}
  // move constructor
  FastCsvReader(FastCsvReader &&other) noexcept
      : filename(std::move(other.filename)), data(other.data),
        filesize(other.filesize), fd(other.fd),
        headers(std::move(other.headers)), rows(std::move(other.rows)),
        num_columns(other.num_columns), num_rows(other.num_rows),
        has_header(other.has_header) {
    other.data = nullptr;
    other.fd = -1;
  }
  // copy assignment operator
  FastCsvReader &operator=(const FastCsvReader &other) {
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
  // move assignment operator
  FastCsvReader &operator=(FastCsvReader &&other) noexcept {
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
  ~FastCsvReader() {
    if (data && data != MAP_FAILED)
      munmap(data, filesize);
    if (fd != -1)
      close(fd);
  }
  void print() const {
    int count = 0;

    for (const auto &row : rows) {
      std::cout << row << " ";
      count += 1;
      if (count % num_columns == 0)
        std::cout << "\n";
    }
  }
  template <typename T> T convert(std::string_view val) const {
    if constexpr (std::is_same_v<T, int>) {
      return std::stoi(std::string(val));
    } else if constexpr (std::is_same_v<T, double>) {
      return std::stod(std::string(val));
    } else if constexpr (std::is_same_v<T, std::string>) {
      return std::string(val);
    } else if constexpr (std::is_same_v<T, float>) {
      return std::stof(std::string(val));
    } else {
      throw std::runtime_error("Invalid Type!");
    }
  }
  template <typename T> std::vector<T> getCols(std::string_view colName) const {
    // Find column index
    int colIndex = -1;
    for (size_t i = 0; i < num_columns; ++i) {
      if (headers[i] == colName) {
        colIndex = static_cast<int>(i);
        break;
      }
    }
    if (colIndex == -1) {
      throw std::runtime_error("No matching column: " + std::string(colName));
    }

    std::vector<T> cols;
    cols.reserve(num_rows);
    for (size_t i = 0; i < num_rows; ++i) {
      size_t idx = i * num_columns + colIndex;
      cols.emplace_back(convert<T>(rows[idx]));
    }
    return cols;
  }
};

int main(int argc, char *argv[]) {
  // Create an instance or test the class here
  if (argc != 2) {
    std::cerr << "Usage: " << argv[0] << " <csv_file>" << std::endl;
    return 1;
  }
  auto start = std::chrono::high_resolution_clock::now();

  FastCsvReader reader(argv[1]);
  auto end = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> time_elapsed = end - start;
  std::cout << "Time taken to start parsing: " << time_elapsed.count()
            << " seconds" << std::endl;
  // reader.print();
  return 0;
}