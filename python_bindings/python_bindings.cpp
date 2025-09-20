#include "fastcsvReader.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(fastcsv, m) {
  py::class_<FastCsvReader>(m, "FastCsvReader")
      .def(py::init<const char *>())
      .def("getCols", &FastCsvReader::getCols<double>)
      .def("apply", [](FastCsvReader &r, py::function f, std::string_view col) {
        return r.apply<double>([f](double x) { return f(x).cast<double>(); },
                               col);
      });
}
