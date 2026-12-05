package com.edgecloud.facelogin

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import android.graphics.BitmapFactory
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.io.File
import java.util.Random
import kotlin.math.sqrt

data class LocalLoginResult(
    val success: Boolean,
    val reason: String,
    val identity: String?,
    val score: Float?,
    val computeMs: Long,
)

data class LocalRegisterResult(
    val success: Boolean,
    val reason: String,
    val duplicateUserId: String? = null,
)

private data class StoredTemplate(val userId: String, val embedding: FloatArray)

data class LocalTemplateUser(val userId: String, val templateCount: Int)

private class FaceTemplateDb(context: Context) : SQLiteOpenHelper(
    context.applicationContext,
    "face_templates.db",
    null,
    1,
) {
    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE templates(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                embedding BLOB NOT NULL,
                hash0 INTEGER NOT NULL,
                hash1 INTEGER NOT NULL,
                hash2 INTEGER NOT NULL,
                hash3 INTEGER NOT NULL,
                hash4 INTEGER NOT NULL,
                hash5 INTEGER NOT NULL,
                hash6 INTEGER NOT NULL,
                hash7 INTEGER NOT NULL,
                created_at INTEGER NOT NULL
            )
            """.trimIndent(),
        )
        for (index in 0 until 8) db.execSQL("CREATE INDEX idx_templates_hash$index ON templates(hash$index)")
        db.execSQL("CREATE INDEX idx_templates_user ON templates(user_id)")
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) = Unit
}

class LocalFaceEngine(private val context: Context) {
    companion object {
        private const val EMBEDDING_DIMENSION = 512
        private const val HASH_TABLES = 8
        private const val HASH_BITS = 8
        // A face that would be accepted by login must not be allowed to
        // register again under another ID.
        private const val DUPLICATE_THRESHOLD = .35f
        private const val EXACT_SCAN_LIMIT = 10_000L
    }

    private val environment = OrtEnvironment.getEnvironment()
    private val preferences = context.getSharedPreferences("local_face_templates", Context.MODE_PRIVATE)
    private val database = FaceTemplateDb(context)
    private var session: OrtSession? = null
    private var legacyMigrated = false
    private val migrationLock = Any()
    private var previousCpuTotal = 0L
    private var previousCpuIdle = 0L
    private val hyperplanes: Array<Array<FloatArray>> by lazy {
        Array(HASH_TABLES) { table ->
            val random = Random(0x5EEDL + table)
            Array(HASH_BITS) {
                FloatArray(EMBEDDING_DIMENSION) { if (random.nextBoolean()) 1f else -1f }
            }
        }
    }

    private fun session(): OrtSession {
        return session ?: environment.createSession(
            context.assets.open("buffalo_sc_w600k_mbf.onnx").use { it.readBytes() },
            OrtSession.SessionOptions(),
        ).also { session = it }
    }

    /** Read whole-device CPU utilization from Android's procfs counters. */
    fun cpuUsagePercent(): Float {
        return try {
            val fields = File("/proc/stat").useLines { lines ->
                lines.firstOrNull { it.startsWith("cpu ") }
                    ?.trim()
                    ?.split(Regex("\\s+"))
                    ?.drop(1)
                    ?.mapNotNull { it.toLongOrNull() }
            } ?: return 0f
            if (fields.size < 4) return 0f
            val idle = fields[3] + (fields.getOrNull(4) ?: 0L)
            val total = fields.sum()
            val totalDelta = total - previousCpuTotal
            val idleDelta = idle - previousCpuIdle
            previousCpuTotal = total
            previousCpuIdle = idle
            if (totalDelta <= 0L) 0f else {
                ((totalDelta - idleDelta).toDouble() / totalDelta * 100.0)
                    .toFloat()
                    .coerceIn(0f, 100f)
            }
        } catch (error: Exception) {
            Log.w("LocalFaceEngine", "Unable to read local CPU usage", error)
            0f
        }
    }

    private suspend fun embedding(jpeg: ByteArray, faceBox: FaceBox? = null): Pair<FloatArray, Long> = withContext(Dispatchers.Default) {
        val started = System.nanoTime()
        val bitmap = BitmapFactory.decodeByteArray(jpeg, 0, jpeg.size) ?: error("INVALID_IMAGE")
        val crop = faceBox?.let { box ->
            val left = (box.left * bitmap.width).toInt().coerceIn(0, bitmap.width - 1)
            val top = (box.top * bitmap.height).toInt().coerceIn(0, bitmap.height - 1)
            val right = (box.right * bitmap.width).toInt().coerceIn(left + 1, bitmap.width)
            val bottom = (box.bottom * bitmap.height).toInt().coerceIn(top + 1, bitmap.height)
            android.graphics.Bitmap.createBitmap(bitmap, left, top, right - left, bottom - top)
        } ?: bitmap
        val resized = android.graphics.Bitmap.createScaledBitmap(crop, 112, 112, true)
        // ONNX Runtime infers the tensor element type from the Java NIO
        // buffer. A ByteBuffer is treated as byte/int8 data and does not
        // match the model's float input, which made Local registration fail
        // before any template could be written. Use a FloatBuffer explicitly.
        val input = FloatBuffer.allocate(3 * 112 * 112)
        for (channel in 0 until 3) {
            for (y in 0 until 112) {
                for (x in 0 until 112) {
                    val pixel = resized.getPixel(x, y)
                    val value = when (channel) {
                        0 -> android.graphics.Color.red(pixel)
                        1 -> android.graphics.Color.green(pixel)
                        else -> android.graphics.Color.blue(pixel)
                    }
                    input.put((value - 127.5f) / 127.5f)
                }
            }
        }
        input.rewind()
        val tensor = OnnxTensor.createTensor(environment, input, longArrayOf(1, 3, 112, 112))
        val result = session().run(mapOf("input.1" to tensor))
        val raw = (result[0].value as Array<FloatArray>)[0]
        val norm = sqrt(raw.sumOf { it.toDouble() * it.toDouble() }).toFloat().coerceAtLeast(1e-6f)
        result.close()
        tensor.close()
        resized.recycle()
        if (crop !== bitmap) crop.recycle()
        bitmap.recycle()
        raw.map { it / norm }.toFloatArray() to ((System.nanoTime() - started) / 1_000_000L)
    }

    suspend fun register(userId: String, frames: List<Pair<ByteArray, FaceBox?>>): LocalRegisterResult = withContext(Dispatchers.Default) {
        if (frames.isEmpty()) return@withContext LocalRegisterResult(false, "NO_FRAMES")
        val vectors = try {
            frames.map { (jpeg, box) -> embedding(jpeg, box).first }
        } catch (error: Exception) {
            Log.e("LocalFaceEngine", "Embedding failed during registration", error)
            return@withContext LocalRegisterResult(false, "LOCAL_REGISTER_FAILED")
        }
        val db = database.writableDatabase
        migrateLegacyTemplates(db)
        db.beginTransaction()
        try {
            vectors.forEach { vector ->
                val duplicate = bestMatch(db, vector)
                if (duplicate != null && duplicate.second >= DUPLICATE_THRESHOLD) {
                    return@withContext LocalRegisterResult(false, "DUPLICATE_FACE", duplicate.first)
                }
            }
            vectors.forEach { vector -> insert(db, userId.trim(), vector) }
            db.setTransactionSuccessful()
            LocalRegisterResult(true, "REGISTERED")
        } finally {
            db.endTransaction()
        }
    }

    suspend fun login(jpeg: ByteArray, faceBox: FaceBox? = null, threshold: Float = .35f): LocalLoginResult {
        return try {
            val (vector, computeMs) = embedding(jpeg, faceBox)
            val db = database.readableDatabase
            migrateLegacyTemplates(db)
            val best = bestMatch(db, vector)
            if (best != null && best.second >= threshold) {
                LocalLoginResult(true, "IDENTIFIED", best.first, best.second, computeMs)
            } else {
                LocalLoginResult(false, if (best == null) "NO_TEMPLATE" else "LOW_MATCH_SCORE", best?.first, best?.second, computeMs)
            }
        } catch (error: Exception) {
            Log.e("LocalFaceEngine", "Embedding failed during login", error)
            LocalLoginResult(false, error.message ?: "MODEL_UNAVAILABLE", null, null, 0)
        }
    }

    suspend fun listUsers(): List<LocalTemplateUser> = withContext(Dispatchers.IO) {
        val db = database.writableDatabase
        migrateLegacyTemplates(db)
        db.rawQuery(
            "SELECT user_id, COUNT(*) FROM templates GROUP BY user_id ORDER BY user_id COLLATE NOCASE",
            null,
        ).use { cursor ->
            val users = mutableListOf<LocalTemplateUser>()
            while (cursor.moveToNext()) users += LocalTemplateUser(cursor.getString(0), cursor.getInt(1))
            users
        }
    }

    suspend fun deleteUser(userId: String): Boolean = withContext(Dispatchers.IO) {
        val normalized = userId.trim()
        if (normalized.isEmpty()) return@withContext false
        val db = database.writableDatabase
        migrateLegacyTemplates(db)
        db.delete("templates", "user_id = ?", arrayOf(normalized)) >= 0
    }

    private fun insert(db: SQLiteDatabase, userId: String, vector: FloatArray) {
        val hashes = signatures(vector)
        val values = ContentValues().apply {
            put("user_id", userId)
            put("embedding", vector.toBytes())
            hashes.forEachIndexed { index, hash -> put("hash$index", hash) }
            put("created_at", System.currentTimeMillis())
        }
        db.insertOrThrow("templates", null, values)
    }

    private fun bestMatch(db: SQLiteDatabase, vector: FloatArray): Pair<String, Float>? {
        val hashes = signatures(vector)
        val total = db.rawQuery("SELECT COUNT(*) FROM templates", null).use { cursor ->
            if (cursor.moveToFirst()) cursor.getLong(0) else 0L
        }
        if (total == 0L) return null
        var candidates = queryCandidates(db, hashes)
        // The indexed path is used for normal lookups. For a small store, use
        // an exact fallback when a new face lands in a different bucket so
        // registration and login do not miss an existing user.
        if (candidates.isEmpty() && total <= EXACT_SCAN_LIMIT) candidates = queryAll(db)
        var bestUser: String? = null
        var bestScore = -1f
        candidates.forEach { template ->
            val score = cosine(vector, template.embedding)
            if (score > bestScore) {
                bestScore = score
                bestUser = template.userId
            }
        }
        return bestUser?.let { it to bestScore }
    }

    private fun queryCandidates(db: SQLiteDatabase, hashes: IntArray): MutableList<StoredTemplate> {
        val clauses = mutableListOf<String>()
        val args = mutableListOf<String>()
        hashes.forEachIndexed { table, hash ->
            clauses += "hash$table = ?"
            args += hash.toString()
            for (bit in 0 until HASH_BITS) {
                clauses += "hash$table = ?"
                args += (hash xor (1 shl bit)).toString()
            }
        }
        return query(db, clauses.joinToString(" OR "), args.toTypedArray())
    }

    private fun queryAll(db: SQLiteDatabase): MutableList<StoredTemplate> = query(db, null, null)

    private fun query(db: SQLiteDatabase, selection: String?, args: Array<String>?): MutableList<StoredTemplate> {
        val values = mutableListOf<StoredTemplate>()
        db.query("templates", arrayOf("user_id", "embedding"), selection, args, null, null, null).use { cursor ->
            val userColumn = cursor.getColumnIndexOrThrow("user_id")
            val embeddingColumn = cursor.getColumnIndexOrThrow("embedding")
            while (cursor.moveToNext()) values += StoredTemplate(cursor.getString(userColumn), cursor.getBlob(embeddingColumn).toFloatArray())
        }
        return values
    }

    private fun signatures(vector: FloatArray): IntArray = IntArray(HASH_TABLES) { table ->
        var hash = 0
        for (bit in 0 until HASH_BITS) {
            var dot = 0f
            val plane = hyperplanes[table][bit]
            for (dimension in vector.indices) dot += vector[dimension] * plane[dimension]
            if (dot >= 0f) hash = hash or (1 shl bit)
        }
        hash
    }

    private fun cosine(left: FloatArray, right: FloatArray): Float {
        var value = 0f
        for (index in left.indices) value += left[index] * right[index]
        return value
    }

    private fun migrateLegacyTemplates(db: SQLiteDatabase) {
        if (legacyMigrated) return
        synchronized(migrationLock) {
            if (legacyMigrated) return
            if (preferences.getBoolean("sqlite_migrated", false)) {
                legacyMigrated = true
                return
            }
            val legacy = JSONArray(preferences.getString("templates", "[]"))
            db.beginTransaction()
            try {
                for (index in 0 until legacy.length()) {
                    val item = legacy.optJSONObject(index) ?: continue
                    val values = item.optJSONArray("embedding") ?: continue
                    if (values.length() != EMBEDDING_DIMENSION) continue
                    val vector = FloatArray(EMBEDDING_DIMENSION) { values.optDouble(it, 0.0).toFloat() }
                    insert(db, item.optString("user_id", "unknown"), vector)
                }
                db.setTransactionSuccessful()
                preferences.edit().putBoolean("sqlite_migrated", true).commit()
                legacyMigrated = true
            } finally {
                db.endTransaction()
            }
        }
    }

    private fun FloatArray.toBytes(): ByteArray {
        val buffer = ByteBuffer.allocate(size * 4).order(ByteOrder.nativeOrder())
        buffer.asFloatBuffer().put(this)
        return buffer.array()
    }

    private fun ByteArray.toFloatArray(): FloatArray {
        val result = FloatArray(size / 4)
        ByteBuffer.wrap(this).order(ByteOrder.nativeOrder()).asFloatBuffer().get(result)
        return result
    }
}
