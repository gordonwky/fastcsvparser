#include "fastcsvReader.hpp"
#include <chrono>
#include <iostream>

int main(int argc, char *argv[]) {
  if (argc < 2) {
    std::cerr << "Usage: " << argv[0] << " <csv_file>" << std::endl;
    return 1;
  }
  int rows = argc >= 3 ? std::stoi(argv[2]) : 0;
  int cols = argc >= 4 ? std::stoi(argv[3]) : 0;
  auto start = std::chrono::high_resolution_clock::now();

  FastCsvReader reader(argv[1], rows, cols);
  // std::vector<double> SepalLengthCm =
  // reader.getCols<double>("SepalLengthCm"); reader.print();

  auto end = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> time_elapsed = end - start;
  std::cout << "Time taken to parse: " << time_elapsed.count() << " seconds"
            << std::endl;

  return 0;
}
