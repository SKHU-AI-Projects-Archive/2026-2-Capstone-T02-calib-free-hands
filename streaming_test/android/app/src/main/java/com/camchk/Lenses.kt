package com.camchk

import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager

/** One lens choice on the screen: [ratio] is the label (0.5x / 1x), [cameraId] the camera that has to be open. */
data class Lens(val ratio: Float, val cameraId: String) {
    val label: String get() = (if (ratio % 1f == 0f) ratio.toInt().toString() else ratio.toString()) + "×"
}

object Lenses {
    // A back camera counts as ultra-wide when its field of view is at least this much wider than the main one.
    private const val ULTRA_WIDE_FACTOR = 1.4f

    /**
     * The lenses this phone offers, from the camera list: 1x = the main back camera (the first back id),
     * 0.5x = a separate ultra-wide back camera if the phone lists one (the Galaxy Note20 lists it as its own id).
     */
    fun available(manager: CameraManager): List<Lens> {
        val backs = manager.cameraIdList.mapNotNull { id ->
            val c = manager.getCameraCharacteristics(id)
            if (c.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK) id to c else null
        }
        val (mainId, mainChars) = backs.firstOrNull() ?: return emptyList()
        val result = mutableListOf<Lens>()

        // focal length / sensor width: the smaller, the wider the view.
        fun width(c: CameraCharacteristics): Float? {
            val f = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: return null
            val w = c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)?.width ?: return null
            return f / w
        }
        val mainView = width(mainChars)
        if (mainView != null) {
            val ultra = backs.drop(1)
                .mapNotNull { (id, c) -> width(c)?.let { id to it } }
                .filter { mainView / it.second >= ULTRA_WIDE_FACTOR }
                .minByOrNull { it.second }
            if (ultra != null) result += Lens(0.5f, ultra.first)
        }
        result += Lens(1f, mainId)
        return result
    }
}
