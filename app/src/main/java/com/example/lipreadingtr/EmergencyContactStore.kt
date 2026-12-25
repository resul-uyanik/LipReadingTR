package com.example.lipreadingtr

import android.content.Context

class EmergencyContactStore(context: Context) {

    data class Contact(val name: String, val phone: String)

    private val prefs = context.getSharedPreferences("emergency_contact_prefs", Context.MODE_PRIVATE)

    fun save(name: String, phone: String) {
        prefs.edit()
            .putString("name", name.trim())
            .putString("phone", phone.trim())
            .apply()
    }

    fun get(): Contact? {
        val phone = prefs.getString("phone", "")?.trim().orEmpty()
        if (phone.isEmpty()) return null
        val name = prefs.getString("name", "")?.trim().orEmpty().ifEmpty { "Refakatçi" }
        return Contact(name, phone)
    }

    fun clear() {
        prefs.edit().clear().apply()
    }
}
