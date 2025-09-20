#ifndef FASTCSVREADER_HPP
#define FASTCSVREADER_HPP

#pragma once
#include <algorithm>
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
#include <utility>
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

class FastCsvReader {
private:
  std::string filename;
  char *data = nullptr;
  size_t filesize = 0;
  int fd = -1;
  std::vector<std::string_view> headers;
  std::vector<std::string_view> rows;
  size_t num_columns = 0;
  size_t num_rows = 0;
  bool has_header = true;

public:
  FastCsvReader(const char *filename, const int numRows, const int numCols);
  FastCsvReader(const char *filename);

  // copy/move
  FastCsvReader(const FastCsvReader &other);
  FastCsvReader(FastCsvReader &&other) noexcept;
  FastCsvReader &operator=(const FastCsvReader &other);
  FastCsvReader &operator=(FastCsvReader &&other) noexcept;
  std::vector<std::string> operator[](size_t rowIndex) const;

  ~FastCsvReader();

  void print() const;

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

    std::vector<T> cols(num_rows);
#pragma omp parallel for
    for (size_t i = 1; i < num_rows; ++i) {
      size_t idx = i * num_columns + colIndex;
      cols[i] = convert<T>(rows[idx]);
    }
    return cols;
  }

  template <typename T, typename Func>
  std::vector<T> apply(Func &&func, std::string_view colName) const {
    std::vector<T> col = getCols<T>(colName);
    std::transform(col.begin(), col.end(), col.begin(),
                   std::forward<Func>(func));
    return col;
  }
};

#endif // FASTCSVREADER_HPP