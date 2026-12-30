// Phase 1 CPU-only stub for nc::gpu symbols referenced by core/tier/tier.cpp.
// Replaced by the full Vulkan 1.4 RDNA 3/4 backend in Phase 2.
#include "cuda.h"
#include "expert.h"
#include <cstdlib>

namespace nc::gpu {

void* alloc_pinned(size_t bytes) { return aligned_malloc(bytes ? bytes : 64, 4096); }
void  free_pinned(void* p) { aligned_free(p); }

Stream stream_create(bool, int) { return nullptr; }
void   stream_destroy(Stream) {}
Stream current_stream() { return nullptr; }
void   set_stream(Stream) {}
void   flush() {}
void   flush(Stream) {}

Event event_create(bool, bool) { return reinterpret_cast<Event>(1); }
void  event_destroy(Event) {}
void  record(Event) {}
void  record(Event, Stream) {}
bool  event_done(Event) { return true; }
void  event_wait(Event) {}
void  stream_wait(Stream, Event) {}

size_t slab_record_bytes(const ExpertSlab*) { die("Phase 1 CPU-only build: no GPU ExpertSlab"); }
int    slab_slots(const ExpertSlab*) { die("Phase 1 CPU-only build: no GPU ExpertSlab"); }
int    slab_top_k(const ExpertSlab*) { die("Phase 1 CPU-only build: no GPU ExpertSlab"); }
void   slab_upload(ExpertSlab*, int, const u8*) { die("Phase 1 CPU-only build: no GPU ExpertSlab"); }
void   slab_download(ExpertSlab*, int, u8*) { die("Phase 1 CPU-only build: no GPU ExpertSlab"); }
void   slab_upload_async(ExpertSlab*, int, const u8*) { die("Phase 1 CPU-only build: no GPU ExpertSlab"); }
void   slab_download_async(ExpertSlab*, int, u8*) { die("Phase 1 CPU-only build: no GPU ExpertSlab"); }
int    slab_turn(ExpertSlab*, int) { return 0; }
void   slab_turn(ExpertSlab*, const int*, int) {}

} // namespace nc::gpu
