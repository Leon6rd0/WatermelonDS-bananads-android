#pragma once

#include <android/trace.h>

namespace MelonDSAndroid
{
class FrameTraceScope
{
public:
    explicit FrameTraceScope(const char* name) : enabled(ATrace_isEnabled())
    {
        if (enabled)
            ATrace_beginSection(name);
    }

    ~FrameTraceScope()
    {
        if (enabled)
            ATrace_endSection();
    }

    FrameTraceScope(const FrameTraceScope&) = delete;
    FrameTraceScope& operator=(const FrameTraceScope&) = delete;

private:
    const bool enabled;
};
}
