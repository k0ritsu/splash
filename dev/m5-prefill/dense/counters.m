#import <Metal/Metal.h>
int main() {
  @autoreleasepool {
    for (id<MTLCounterSet> set in MTLCreateSystemDefaultDevice().counterSets)
      for (id<MTLCounter> c in set.counters)
        printf("%s %s\n", set.name.UTF8String, c.name.UTF8String);
  }
}
