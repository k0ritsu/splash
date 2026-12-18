#pragma once

// Element strides of the resident row-major buffers shared by host and Metal.
namespace nano_layout {
enum : unsigned {
  rows = 8,
  activation = 40960,
  projection = 262144,
  streams = 3 * 3072,
  scratch = 3072,
  routes = 10,
  scores = 16 * 2048,
  parameters = 120,
  trace = 72 * streams,
};
}
