/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
 */
package com.nvidia.spark.rapids.jni;

import ai.rapids.cudf.HostMemoryBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/** Actual-byte checks for the native host API used by the Spark diagnostic reader. */
public final class NativeFileSourceHostProbe {
  private static void check(boolean condition, String message) {
    if (!condition) throw new AssertionError(message);
  }

  private static void verify(NativeFileSource source, byte[] expected) {
    try (HostMemoryBuffer buffer = HostMemoryBuffer.allocate(128)) {
      buffer.setMemory(0, 128, (byte) 0x5a);
      source.readToHost(new long[]{4097, 2, expected.length, 100},
          new long[]{31, 13, 0, 7}, buffer, new long[]{71, 4, 0, 40});
      byte[] actual = new byte[128];
      buffer.getBytes(actual, 0, 0, actual.length);
      byte[] correct = new byte[128];
      Arrays.fill(correct, (byte) 0x5a);
      System.arraycopy(expected, 4097, correct, 71, 31);
      System.arraycopy(expected, 2, correct, 4, 13);
      System.arraycopy(expected, 100, correct, 40, 7);
      check(Arrays.equals(actual, correct), "sparse/reordered bytes or destination guards differ");
      boolean rejected = false;
      try {
        source.readToHost(new long[]{0, expected.length - 1}, new long[]{8, 2},
            buffer, new long[]{0, 8});
      } catch (RuntimeException e) { rejected = true; }
      check(rejected, "EOF range was accepted");
      buffer.getBytes(actual, 0, 0, actual.length);
      check(Arrays.equals(actual, correct), "invalid ranges modified destination before validation");
      rejected = false;
      try {
        source.readToHost(new long[]{0}, new long[]{2}, buffer, new long[]{127});
      } catch (IllegalArgumentException e) { rejected = true; }
      check(rejected, "destination overflow was accepted");
    }
  }

  public static void main(String[] args) throws Exception {
    Path path = Files.createTempFile("native-file-source-probe-", ".bin");
    byte[] expected = new byte[131077];
    for (int i = 0; i < expected.length; i++) expected[i] = (byte) (i * 37 + i / 251);
    Files.write(path, expected);
    try {
      NativeFileSource source = NativeFileSource.open(path.toString());
      try {
        check(source.size() == expected.length, "file size differs");
        verify(source, expected);
        ExecutorService pool = Executors.newFixedThreadPool(4);
        try {
          List<Callable<Void>> tasks = new ArrayList<>();
          for (int i = 0; i < 16; i++) tasks.add(() -> { verify(source, expected); return null; });
          for (Future<Void> future : pool.invokeAll(tasks)) future.get();
        } finally { pool.shutdown(); }
      } finally { source.close(); }
      source.close();
      boolean rejected = false;
      try { source.size(); } catch (IllegalStateException e) { rejected = true; }
      check(rejected, "closed source remained usable");
      try (NativeFileSource reopened = NativeFileSource.open(path.toString())) {
        verify(reopened, expected);
      }
    } finally { Files.delete(path); }
    boolean rejected = false;
    try (NativeFileSource missing = NativeFileSource.open(path.toString())) {
      throw new AssertionError("missing file was opened");
    } catch (RuntimeException e) { rejected = true; }
    check(rejected, "missing file was accepted");
    System.out.println("NATIVE_FILE_SOURCE_HOST_PROBE_PASSED actual bytes, guards, EOF, concurrent reads, reuse, close, missing file");
  }
}
